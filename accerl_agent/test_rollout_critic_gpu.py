"""Opt-in integration check using a tiny local model, with no downloads.

ACCERL_RUN_GPU_TESTS=1 CUDA_VISIBLE_DEVICES=<idle GPU> <project-python> \
    -m unittest accerl_agent.test_rollout_critic_gpu -v
"""
from __future__ import annotations

import asyncio
import os
import tempfile
import unittest
from unittest.mock import patch

import torch

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")


@unittest.skipUnless(os.environ.get("ACCERL_RUN_GPU_TESTS") == "1", "opt-in GPU integration test")
class RolloutCriticGPUIntegration(unittest.IsolatedAsyncioTestCase):
    async def test_generation_values_match_hf_with_chunking_cache_and_weight_update(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from accerl_agent.agent_textworld import (
            InterruptibleGenerationRunner,
            OnlineGenerationState,
            create_async_engine,
            shutdown_vllm_engine,
        )
        from accerl_agent.ppo_value import TokenValueHead
        from accerl_agent.rollout_critic import RolloutCriticClient

        with tempfile.TemporaryDirectory(prefix="accerl-critic-smoke-") as directory:
            torch.manual_seed(37)
            model = Qwen2ForCausalLM(Qwen2Config(
                vocab_size=128, hidden_size=64, intermediate_size=128,
                num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                max_position_embeddings=256, bos_token_id=1, eos_token_id=None,
                pad_token_id=0, tie_word_embeddings=False,
            )).to(dtype=torch.bfloat16).eval()
            model.save_pretrained(directory)
            engine = create_async_engine(
                model=directory, skip_tokenizer_init=True, dtype="bfloat16",
                enforce_eager=True, max_model_len=128, max_num_seqs=4,
                max_num_batched_tokens=32, enable_chunked_prefill=True,
                enable_prefix_caching=True, block_size=16, gpu_memory_utilization=0.05,
                distributed_executor_backend="mp",
                worker_extension_cls="accerl_agent.rollout_critic.RolloutCriticWorkerExtension",
            )
            try:
                client = RolloutCriticClient(engine)
                head = TokenValueHead(64).eval()
                with torch.no_grad():
                    head.weight.copy_(torch.linspace(-0.05, 0.05, 64).view(1, -1))
                    head.bias.fill_(0.2)
                state = {name: value.tolist() for name, value in head.state_dict().items()}
                await client.load(state, 3)
                runner = InterruptibleGenerationRunner(
                    engine, temperature=0.0, collect_logprobs=True, rollout_critic=client,
                )
                runner.version = 3
                prompts = [[3 + i % 100 for i in range(61)], [4 + i % 99 for i in range(37)]]
                max_new_tokens = 5
                model = model.to("cuda")
                head = head.to("cuda")

                def assert_matches_hf(prompt, result, version):
                    self.assertEqual(len(result.output_tokens), max_new_tokens)
                    self.assertEqual(len(result.output_logprobs), max_new_tokens)
                    self.assertEqual(result.output_value_versions, [version] * max_new_tokens)
                    tokens = torch.tensor([prompt + result.output_tokens], device="cuda")
                    with torch.inference_mode():
                        hidden = model.model(tokens).last_hidden_state[0]
                        predecessors = hidden[len(prompt) - 1 : len(prompt) + len(result.output_tokens) - 1]
                        expected = head(predecessors).cpu()
                    torch.testing.assert_close(
                        torch.tensor(result.output_values), expected, atol=0.006, rtol=0.02,
                    )

                cold = await asyncio.gather(*(
                    runner.generate(OnlineGenerationState(index, prompt, max_new_tokens))
                    for index, prompt in enumerate(prompts)
                ))
                for prompt, result in zip(prompts, cold, strict=True):
                    assert_matches_hf(prompt, result, 3)

                generate = engine.generate
                cached_token_counts = []

                async def record_cache_hits(*args, **kwargs):
                    async for output in generate(*args, **kwargs):
                        if output.num_cached_tokens is not None:
                            cached_token_counts.append(output.num_cached_tokens)
                        yield output

                with patch.object(engine, "generate", new=record_cache_hits):
                    warm = await runner.generate(OnlineGenerationState(2, prompts[0], max_new_tokens))
                self.assertGreater(max(cached_token_counts, default=0), 0)
                assert_matches_hf(prompts[0], warm, 3)

                await engine.pause_generation(mode="abort", clear_cache=True)
                state["bias"] = [0.7]
                await client.load(state, 4)
                runner.version = 4
                await engine.resume_generation()
                with torch.no_grad():
                    head.bias.fill_(0.7)
                updated = await runner.generate(OnlineGenerationState(3, prompts[0], max_new_tokens))
                assert_matches_hf(prompts[0], updated, 4)
                self.assertAlmostEqual(updated.output_values[0] - cold[0].output_values[0], 0.5, delta=0.006)
            finally:
                await shutdown_vllm_engine(engine)


if __name__ == "__main__":
    unittest.main()
