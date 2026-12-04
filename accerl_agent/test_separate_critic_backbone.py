"""CPU regression tests for independent PPO backbones on a tiny local Qwen-MoE."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from transformers import AutoModelForCausalLM, Qwen2MoeConfig, Qwen2MoeForCausalLM

from accerl_agent import agent_textworld as agent
from accerl_agent.rl_data import RawPPOSample


def load_cpu_critic(args):
    # Exercise the production choice of shared or saved critic checkpoint.
    # The CPU model uses eager attention for its single packed trajectory.
    def load_eager(_args, _device, _dtype, _log, model_class, source):
        return model_class.from_pretrained(source, local_files_only=True, attn_implementation="eager")

    with patch.object(agent, "_load_training_model", side_effect=load_eager):
        return agent.build_critic_backbone(args, "cpu", torch.bfloat16, log=False)


class SeparateCriticBackboneTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        config = Qwen2MoeConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16,
            shared_expert_intermediate_size=16, tie_word_embeddings=False,
            attn_implementation="eager", attention_dropout=0.0,
        )
        worker = agent.FSDPTrainWorker.__new__(agent.FSDPTrainWorker)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            worker.model = Qwen2MoeForCausalLM(config).eval()
        worker.model.save_pretrained(self.directory)
        worker.device = torch.device("cpu")
        worker.args = SimpleNamespace(
            model_path=str(self.directory), rl_algorithm="ppo", clip_mode="gipo",
            gipo_sigma=0.3, old_new_kl_coef=0.05, value_loss_coef=0.25,
            train_ep_size=1, max_steps=2500, sync_every_optimizer_steps=1,
            grad_accum_steps=None, train_token_budget=8192, train_max_sequences_per_pack=0,
        )
        worker.critic_backbone = load_cpu_critic(worker.args).eval()
        worker.value_head, loaded = agent.build_value_head(worker.args, worker.model, worker.device)
        self.assertFalse(loaded)
        self.assertEqual(worker.value_head.weight.count_nonzero().item(), 0)
        # After its first Adam update the zero-initialized head carries a
        # nonzero gradient into the backbone. Test that state explicitly.
        with torch.no_grad():
            worker.value_head.weight.copy_(torch.linspace(-0.1, 0.1, config.hidden_size))
        self.worker = worker

    def test_shared_initial_predictions_and_separate_loss_gradients(self):
        worker = self.worker
        critic_params = dict(worker.critic_backbone.named_parameters())
        actor_params = dict(worker.model.model.named_parameters())
        self.assertEqual(critic_params.keys(), actor_params.keys())
        for name, actor_param in actor_params.items():
            torch.testing.assert_close(actor_param, critic_params[name], rtol=0, atol=0)
            self.assertNotEqual(actor_param.data_ptr(), critic_params[name].data_ptr())

        sample = RawPPOSample(
            input_ids=(1, 2, 3, 4, 5, 6, 7), response_spans=((2, 4), (5, 6)),
            response_logprobs=(-1.0, -1.0, -1.0), response_rewards=(0.0, 1.0, 2.0),
            boundary_kind="truncated", behavior_version=0,
        )
        batch = agent._make_ppo_varlen_batch_unchecked([sample])
        with torch.no_grad():
            with patch.object(worker, "critic_backbone", None):
                shared = worker._forward_ppo_token_view(batch, max_seqlen=7)
            separate = worker._forward_ppo_token_view(batch, max_seqlen=7)
            for name in ("current_logprobs", "current_values", "bootstrap_values"):
                torch.testing.assert_close(getattr(shared, name), getattr(separate, name))
            self.assertEqual(separate.bootstrap_mask.tolist(), [True])
            batch["response_logprobs"] = separate.current_logprobs.clone()

        for policy_only in (True, False):
            with self.subTest(policy_only=policy_only):
                modules = (worker.model, worker.critic_backbone, worker.value_head)
                for module in modules:
                    module.zero_grad(set_to_none=True)
                worker.args.value_loss_coef = 0.0 if policy_only else 0.25
                view = worker._forward_ppo_token_view(batch, max_seqlen=7)
                advantages = torch.full_like(view.current_values, float(policy_only))
                loss, _ = worker._compute_ppo_loss_from_targets_unchecked(
                    view, raw_advantages=advantages, actor_advantages=advantages,
                    returns=view.current_values.detach() + 1.0, check_early_stop=False,
                )
                self.assertGreater(loss.abs().item(), 0)
                loss.backward()
                has_gradient = [
                    any(p.grad is not None and p.grad.count_nonzero().item() > 0 for p in m.parameters())
                    for m in (worker.model.model, worker.model.lm_head, worker.critic_backbone, worker.value_head)
                ]
                self.assertEqual(has_gradient, [policy_only, policy_only, not policy_only, not policy_only])

    def test_checkpoint_reloads_updated_critic_and_actor_independently(self):
        worker = self.worker
        with torch.no_grad():
            worker.critic_backbone.norm.weight.add_(0.5)
            worker.value_head.bias.fill_(0.125)
        worker.rank = 0
        worker.fsdp_world_size = 1
        worker.optimizer_step = worker.train_micro_step = 1
        worker.compute_dtype_name = worker.transfer_dtype_name = "bfloat16"
        worker.tokenizer = Mock()
        worker.policy_params = list(worker.model.named_parameters())
        worker.value_head_params = list(worker.value_head.named_parameters())
        # With one unsharded CPU copy, full_tensor() is the identity.
        with patch.object(torch.nn.Parameter, "full_tensor", lambda p: p, create=True), patch.object(agent.dist, "barrier"):
            result = worker.save_checkpoint(str(self.directory), "updated")
        self.assertTrue(result["critic_saved"])
        saved = Path(result["checkpoint_dir"])
        manifest = json.loads((saved / "trainer_state.json").read_text())
        self.assertEqual(manifest["critic"]["backbone"], "critic/backbone")
        worker.args.model_path = str(saved)
        restored_actor = AutoModelForCausalLM.from_pretrained(saved, local_files_only=True)
        restored_critic = load_cpu_critic(worker.args)
        restored_head, loaded = agent.build_value_head(worker.args, restored_actor, worker.device)
        self.assertTrue(loaded)
        for expected, restored in (
            (worker.model, restored_actor),
            (worker.critic_backbone, restored_critic),
            (worker.value_head, restored_head),
        ):
            torch.testing.assert_close(expected.state_dict(), restored.state_dict(), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
