"""Use the official PTY and action parser with private, offline containers."""
import logging
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
import uuid

from generator.env import InteractiveContainerEnvironment
from generator.sample_solutions import _extract_action
from train.sky_endless import SkyRLContainerEnv

from prepare import OFFLINE_FLAGS, RUNTIME_FLAGS, VERIFIER_PATH, verifier_command

LOGGER = logging.getLogger(__name__)
INSTANCE_LOCK = threading.Lock()
ACTIVE_INSTANCES = 0
PEAK_INSTANCES = 0


def reset_instance_peak():
    global PEAK_INSTANCES
    with INSTANCE_LOCK:
        PEAK_INSTANCES = ACTIVE_INSTANCES


def instance_peak():
    with INSTANCE_LOCK:
        return PEAK_INSTANCES


REAP_ACTOR_CHILDREN = """
import os
from pathlib import Path
import signal
import sys
import time

if os.readlink("/proc/self/ns/pid") == sys.argv[1] or Path("/proc/1/comm").read_text().strip() != "appinit":
    raise SystemExit("Refusing to reap outside an Apptainer PID namespace")
own_pid = os.getpid()
deadline = time.monotonic() + 5
while time.monotonic() < deadline:
    active = []
    for path in Path("/proc").iterdir():
        if not path.name.isdecimal() or int(path.name) in (1, own_pid):
            continue
        try:
            state = (path / "stat").read_text().rsplit(")", 1)[1].split()[0]
            if state != "Z":
                os.kill(int(path.name), signal.SIGKILL)
                active.append(path)
        except (FileNotFoundError, ProcessLookupError):
            pass
    if not active:
        break
    time.sleep(0.02)
else:
    raise SystemExit("Agent processes remain in the instance")
"""


class PrivateContainer(InteractiveContainerEnvironment):
    def initialize(self, run_initial_tests=True):
        global ACTIVE_INSTANCES, PEAK_INSTANCES
        if not self.sif_path.is_file():
            raise FileNotFoundError(self.sif_path)
        self.instance_lost = False
        self.temp_dir = Path(tempfile.mkdtemp(prefix="endless-verifier-"))
        self.instance_name = f"endless_{uuid.uuid4().hex[:16]}"
        start = [
            "apptainer", "instance", "start", *RUNTIME_FLAGS, *OFFLINE_FLAGS,
            "--writable-tmpfs", "--bind", f"{self.temp_dir}:{Path(VERIFIER_PATH).parent}:ro",
            str(self.sif_path), self.instance_name,
        ]
        try:
            subprocess.run(start, capture_output=True, text=True, check=True, timeout=60, cwd="/")
            with INSTANCE_LOCK:
                self.counted_instance = True
                ACTIVE_INSTANCES += 1
                PEAK_INSTANCES = max(PEAK_INSTANCES, ACTIVE_INSTANCES)
            if run_initial_tests:
                passed, _ = self.run_tests(self.initial_test_path)
                if not passed:
                    raise RuntimeError("Initial-state verifier rejected the instance")
            if not self._start_shell():
                raise RuntimeError("Apptainer PTY startup failed")
            return True
        except BaseException:
            self.cleanup()
            raise

    def cleanup(self):
        global ACTIVE_INSTANCES
        try:
            super().cleanup()
        finally:
            with INSTANCE_LOCK:
                if getattr(self, "counted_instance", False):
                    ACTIVE_INSTANCES -= 1
                    self.counted_instance = False

    def run_tests(self, test):
        staged = self.temp_dir / Path(VERIFIER_PATH).name
        shutil.copyfile(test, staged)
        try:
            result = subprocess.run(
                verifier_command(f"instance://{self.instance_name}", test, offline=False),
                capture_output=True, text=True, timeout=300, cwd="/", check=False,
            )
        finally:
            staged.unlink(missing_ok=True)
        if self._lost_instance(result):
            return False, ""
        if result.returncode not in (0, 1):
            raise RuntimeError(f"Verifier failed to run, exit code {result.returncode}")
        return result.returncode == 0, result.stdout + result.stderr

    def _lost_instance(self, result):
        name = self.instance_name
        if name and result.returncode == 255 and f"no instance found with name {name}" in result.stderr:
            self.instance_lost = True
            LOGGER.warning("Container %s disappeared before grading task %s", name, self.sif_path.parent.name)
            return True
        return False

    def run_final_tests(self):
        self._stop_shell()
        reap = subprocess.run(
            ["apptainer", "exec", *RUNTIME_FLAGS, f"instance://{self.instance_name}",
             "/usr/bin/python3", "-I", "-c", REAP_ACTOR_CHILDREN, os.readlink("/proc/self/ns/pid")],
            capture_output=True, text=True, timeout=12, cwd="/",
        )
        if self._lost_instance(reap):
            return False, ""
        if reap.returncode:
            raise RuntimeError(f"Cannot safely grade {self.sif_path.parent.name}: {reap.stderr.strip()}")
        try:
            return self.run_tests(self.final_test_path)
        except subprocess.TimeoutExpired:
            return False, ""


class EndlessEnvironment(SkyRLContainerEnv):
    def __init__(self, env_config=None, extras=None):
        super().__init__(env_config, extras)
        task_dir = Path(extras["extra_info"]["task_dir"]).resolve()
        if task_dir.name != extras["task_id"] or task_dir.parent.name != "tasks":
            raise ValueError(f"Invalid prepared task directory for {extras['task_id']}")
        self.env = PrivateContainer(
            task_dir / "container.sif", task_dir / "test_initial_state.py",
            task_dir / "test_final_state.py", task_dir / "container.def", verbose=False,
        )
        self.command_count = 0
        self.environment_seconds = 0.0

    def step(self, action):
        start = time.monotonic()
        if time.time() - self.start_time > self.max_time:
            self.close()
            return {
                "observations": [{"role": "user", "content": "Episode timed out."}],
                "reward": 0.0,
                "done": True,
                "metadata": {"goal_reached": False, "timed_out": True},
            }
        self.command_count += int(_extract_action(action)["type"] == "command")
        try:
            return super().step(action)
        finally:
            self.environment_seconds += time.monotonic() - start

    def get_metrics(self):
        return {
            "turns": self.turns,
            "environment_interactions": self.command_count,
            "environment_seconds": self.environment_seconds,
            "instance_lost": int(getattr(self.env, "instance_lost", False)),
        }

    def close(self):
        if self.env.instance_name:
            self.env.cleanup()
        self._initialized = False
