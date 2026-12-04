"""CPU regression checks for launcher cache setup and FlashInfer path handling.

Heavy training imports are intercepted in fresh subprocesses. The FlashInfer
regression executes its installed path assignments and mkdir statement through
AST extraction, so torch/CUDA and the FlashInfer package initializer never run.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "accerl_agent" / "run_agent_textworld.py"
PYTHON = "/mnt/data/lcx4/miniforge3/envs/accerl-agent/bin/python"


LAUNCHER_PROBE = r'''
import importlib.abc
import importlib.util
import json
import os
import runpy
import subprocess
import sys

events = []

class TrainingStub(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "accerl_agent.agent_textworld":
            return importlib.util.spec_from_loader(fullname, self)

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        events.append({"phase": "training_import", "base": os.environ.get("FLASHINFER_WORKSPACE_BASE")})
        def main():
            events.append({"phase": "main", "base": os.environ.get("FLASHINFER_WORKSPACE_BASE")})
            if os.environ.get("CACHE_PROBE_DESCENDANT") == "1":
                child = subprocess.run(
                    [sys.executable, "-c", "import json, os; print(json.dumps(os.environ.get('FLASHINFER_WORKSPACE_BASE')))"],
                    check=True, text=True, capture_output=True,
                )
                events.append({"phase": "descendant", "base": json.loads(child.stdout)})
        module.main = main

sys.meta_path.insert(0, TrainingStub())
runpy.run_path(sys.argv[1], run_name=sys.argv[2])
print(json.dumps({"events": events, "base": os.environ.get("FLASHINFER_WORKSPACE_BASE"), "torch_imported": "torch" in sys.modules, "flashinfer_imported": "flashinfer" in sys.modules}))
'''


FLASHINFER_PATH_PROBE = r'''
import ast
from importlib import metadata
import json
import os
from pathlib import Path
import sys
import sysconfig
from types import SimpleNamespace
from unittest.mock import patch

task_root = Path(sys.argv[1])
fake_home = task_root / "fake-user-directory"
project = task_root / "project-with-local-cache"
fake_home.mkdir()
project.mkdir()
package = Path(sysconfig.get_paths()["purelib"]) / "flashinfer"
env_source = package / "jit" / "env.py"
core_source = package / "jit" / "core.py"
if not env_source.is_file() or not core_source.is_file():
    raise SystemExit("Installed FlashInfer jit/env.py and jit/core.py are required")
version = metadata.version("flashinfer-python")
broken_link = fake_home / ".cache" / "flashinfer" / version
broken_link.parent.mkdir(parents=True)
missing_target = task_root / "nonexistent-old-cache-location"
broken_link.symlink_to(missing_target, target_is_directory=True)

selected_names = {"FLASHINFER_BASE_DIR", "FLASHINFER_CACHE_DIR", "FLASHINFER_WORKSPACE_DIR"}
nodes = []
for node in ast.parse(env_source.read_text()).body:
    targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
    if any(isinstance(target, ast.Name) and target.id in selected_names for target in targets):
        nodes.append(node)
    elif isinstance(node, ast.FunctionDef) and node.name == "_get_workspace_dir_name":
        nodes.append(node)
if len(nodes) != 4:
    raise AssertionError(f"Unexpected installed FlashInfer cache path structure: {len(nodes)} nodes")
env_code = compile(ast.Module(body=nodes, type_ignores=[]), str(env_source), "exec")
mkdir_nodes = []
for node in ast.parse(core_source.read_text()).body:
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
        call = node.value
        if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name) and call.func.value.id == "os" and call.func.attr == "makedirs":
            if call.args and isinstance(call.args[0], ast.Attribute) and call.args[0].attr == "FLASHINFER_WORKSPACE_DIR":
                mkdir_nodes.append(node)
if len(mkdir_nodes) != 1:
    raise AssertionError("Could not uniquely locate FlashInfer's production workspace mkdir")
mkdir_code = compile(ast.Module(body=mkdir_nodes, type_ignores=[]), str(core_source), "exec")

class FixedCompilationContext:
    TARGET_CUDA_ARCHS = {(9, "0a")}

def workspace():
    scope = dict(os=os, pathlib=__import__("pathlib"), CompilationContext=FixedCompilationContext, flashinfer_version=version)
    with patch.object(Path, "home", return_value=fake_home):
        exec(env_code, scope)
    return scope

def create_workspace(scope):
    exec(mkdir_code, dict(os=os, jit_env=SimpleNamespace(**scope)))

# The existing launchers set XDG_CACHE_HOME. FlashInfer's production env.py
# ignores that setting unless its own workspace base is also configured.
os.environ["XDG_CACHE_HOME"] = str(project / ".cache")
os.environ.pop("FLASHINFER_WORKSPACE_BASE", None)
old = workspace()
old_error = None
try:
    create_workspace(old)
except OSError as error:
    old_error = type(error).__name__
if old_error is None:
    raise AssertionError("The dangling default cache link unexpectedly succeeded")

os.environ["FLASHINFER_WORKSPACE_BASE"] = str(project)
new = workspace()
create_workspace(new)
assert new["FLASHINFER_WORKSPACE_DIR"].is_dir()
assert broken_link.is_symlink() and broken_link.readlink() == missing_target
assert not missing_target.exists()
print(json.dumps({
    "version": version,
    "old_error": old_error,
    "old_workspace": str(old["FLASHINFER_WORKSPACE_DIR"]),
    "new_workspace": str(new["FLASHINFER_WORKSPACE_DIR"]),
    "expected_new_workspace": str(project / ".cache" / "flashinfer" / version / "90a"),
    "dangling_link_preserved": broken_link.is_symlink(),
    "torch_imported": "torch" in sys.modules,
    "flashinfer_imported": "flashinfer" in sys.modules,
}))
'''


class LaunchCacheTests(unittest.TestCase):
    def subprocess_env(self, override=None):
        env = dict(os.environ)
        env.pop("FLASHINFER_WORKSPACE_BASE", None)
        if override is not None:
            env["FLASHINFER_WORKSPACE_BASE"] = override
        env.update(
            CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
            OPENBLAS_NUM_THREADS="2", PYTHONPATH=str(ROOT),
        )
        return env

    def probe_launcher(self, *, override=None, run_name="__main__", descendant=False):
        env = self.subprocess_env(override)
        env["CACHE_PROBE_DESCENDANT"] = "1" if descendant else "0"
        with tempfile.TemporaryDirectory(prefix="accerl-launch-cache-") as directory:
            result = subprocess.run(
                [PYTHON, "-c", textwrap.dedent(LAUNCHER_PROBE), str(LAUNCHER), run_name],
                env=env, cwd=directory, text=True, capture_output=True, timeout=30,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertFalse(data["torch_imported"])
        self.assertFalse(data["flashinfer_imported"])
        return data

    def test_default_base_is_project_root_before_heavy_import_and_main(self):
        data = self.probe_launcher()
        self.assertEqual(data["events"], [
            {"phase": "training_import", "base": str(ROOT)},
            {"phase": "main", "base": str(ROOT)},
        ])

    def test_import_only_entrypoint_initializes_base_without_calling_main(self):
        data = self.probe_launcher(run_name="cache_probe_import")
        self.assertEqual(data["events"], [{"phase": "training_import", "base": str(ROOT)}])
        self.assertEqual(data["base"], str(ROOT))

    def test_explicit_workspace_override_is_preserved_at_import_and_main(self):
        with tempfile.TemporaryDirectory(prefix="accerl-explicit-cache-") as directory:
            override = str(Path(directory) / "custom workspace")
            data = self.probe_launcher(override=override)
        self.assertEqual([event["base"] for event in data["events"]], [override, override])
        self.assertEqual(data["base"], override)

    def test_fresh_descendant_inherits_initialized_base_and_explicit_override(self):
        for override in [None, "/tmp/accerl-explicit-inherited-cache"]:
            with self.subTest(override=override):
                data = self.probe_launcher(override=override, descendant=True)
                expected = str(ROOT) if override is None else override
                self.assertEqual(data["events"][-1], {"phase": "descendant", "base": expected})
                self.assertTrue(all(event["base"] == expected for event in data["events"]))

    def test_installed_flashinfer_cache_path_avoids_dangling_default_link(self):
        with tempfile.TemporaryDirectory(prefix="accerl-flashinfer-cache-") as directory:
            result = subprocess.run(
                [PYTHON, "-c", textwrap.dedent(FLASHINFER_PATH_PROBE), directory],
                env=self.subprocess_env(), cwd=directory, text=True, capture_output=True, timeout=30,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        data = json.loads(result.stdout)
        self.assertIn(data["old_error"], {"FileNotFoundError", "FileExistsError", "NotADirectoryError"})
        self.assertEqual(data["new_workspace"], data["expected_new_workspace"])
        self.assertTrue(data["dangling_link_preserved"])
        self.assertFalse(data["torch_imported"])
        self.assertFalse(data["flashinfer_imported"])


if __name__ == "__main__":
    unittest.main()
