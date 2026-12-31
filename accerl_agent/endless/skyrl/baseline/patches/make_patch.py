"""Regenerate the small integration patch against the locked SkyRL revision."""
from difflib import unified_diff
from pathlib import Path
import sys

checkout = Path(sys.argv[1]) / "skyrl-train/skyrl_train"


def edit(path, replacements):
    source = (checkout / path).read_text()
    result = source
    for before, after in replacements:
        if result.count(before) != 1:
            raise RuntimeError(f"Expected exactly one matching source fragment in {path} for {before!r}")
        result = result.replace(before, after, 1)
    relative = "skyrl-train/skyrl_train/" + path
    sys.stdout.writelines(unified_diff(source.splitlines(keepends=True), result.splitlines(keepends=True),
                                     "a/" + relative, "b/" + relative))


edit("trainer.py", [
    (
        "        for epoch in range(start_epoch, self.cfg.trainer.epochs):\n",
        """        completed_last_step = False
        for epoch in range(start_epoch, self.cfg.trainer.epochs):
""",
    ),
    (
        "            self.total_training_steps = len(self.train_dataloader) * self.cfg.trainer.epochs\n",
        """            self.total_training_steps = len(self.train_dataloader) * self.cfg.trainer.epochs
            explicit_steps = getattr(self.cfg.trainer, "max_rollout_steps", None)
            if explicit_steps is not None:
                self.total_training_steps = explicit_steps
                # An epoch-boundary snapshot may restore an exhausted iterator once.
                self.cfg.trainer.epochs = math.ceil(explicit_steps / len(self.train_dataloader)) + 1
""",
    ),
    (
        "        # Prepare weights for sampling\n",
        """        last_step = self.total_training_steps
        pause_step = getattr(self.cfg.trainer, "stop_after_rollout_step", None)
        run_until = min(pause_step, last_step) if pause_step is not None else last_step

        # Prepare weights for sampling
""",
    ),
    (
        "        # initialize kl controller\n",
        """        if self.global_step >= run_until:
            logger.info(f"Reached requested rollout step {run_until}")
            return

        # initialize kl controller
""",
    ),
    (
        "                    if self.cfg.trainer.ckpt_interval > 0 and self.global_step % self.cfg.trainer.ckpt_interval == 0:\n",
        """                    if self.cfg.trainer.ckpt_interval > 0 and (
                        self.global_step % self.cfg.trainer.ckpt_interval == 0 or self.global_step == last_step
                    ):
""",
    ),
    (
        "                        and self.global_step % self.cfg.trainer.hf_save_interval == 0\n",
        """                        and (
                            self.global_step % self.cfg.trainer.hf_save_interval == 0 or self.global_step == last_step
                        )
""",
    ),
    (
        """                self.global_step += 1

                del training_input, generator_output

        pbar.close()
        if self.colocate_all:
            await self.inference_engine_client.sleep()
        if self.cfg.trainer.ckpt_interval > 0:
            with Timer("save_checkpoints", self.all_timings):
                self.save_checkpoints()
                logger.info("Saved final checkpoint.")
        if self.cfg.trainer.hf_save_interval > 0:
            with Timer("save_hf_model", self.all_timings):
                self.save_models()
                logger.info("Saved final model.")
        logger.info("Training done!")
""",
        """                del training_input, generator_output
                if self.global_step == run_until:
                    completed_last_step = True
                    break
                self.global_step += 1
            if completed_last_step:
                break

        pbar.close()
        if not completed_last_step:
            raise RuntimeError(f"Training data exhausted before rollout step {run_until}")
        if self.colocate_all:
            await self.inference_engine_client.sleep()
        logger.info(f"Stopped after rollout step {self.global_step}")
""",
    ),
    (
        '            logger.warning(f"Failed to save dataloader state: {e}")',
        '            raise RuntimeError("Failed to save complete dataloader state") from e',
    ),
    (
        """                logger.warning(f"Failed to load dataloader state: {e}. Dataloader will start from beginning.")
        else:
            logger.warning(
                f"No dataloader state found at {dataloader_state_path}. Dataloader will start from beginning."
            )
""",
        """                raise RuntimeError("Failed to restore complete dataloader state") from e
        else:
            raise FileNotFoundError(f"No dataloader state found at {dataloader_state_path}")
""",
    ),
])

edit("workers/worker.py", [
    (
        '                "policy_entropy": entropy.item(),\n',
        '''                "policy_entropy": entropy.item(),
                "approx_kl_old_new": masked_mean(
                    compute_approx_kl(
                        old_action_log_probs.detach().float(),
                        action_log_probs.detach().float(),
                        loss_mask=loss_mask,
                        kl_estimator_type="k3",
                    ),
                    loss_mask,
                ).item(),
''',
    ),
])
