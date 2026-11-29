import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from grpo_core.backends.pytrio import (
    ClipKLLossMeta,
    PyTrioRunState,
    RemoteRollout,
    ResumableQuestionSampler,
    load_run_state,
    make_clip_kl_loss_fn,
    prepare_clip_kl_batch,
    prepare_zero_grpo_batch,
    save_run_state,
    validate_resume_config,
)


class FakeModelInput:
    @staticmethod
    def from_ints(tokens):
        return list(tokens)


class FakeDatum:
    def __init__(self, model_input, loss_fn_inputs):
        self.model_input = model_input
        self.loss_fn_inputs = loss_fn_inputs


class FakeTrio:
    ModelInput = FakeModelInput
    Datum = FakeDatum


def make_rollout(group_id, reward, answer_reward, token_count=2):
    return RemoteRollout(
        group_id=group_id,
        prompt_text="prompt",
        prompt_tokens=(10, 11),
        completion_text="answer",
        completion_tokens=tuple(range(20, 20 + token_count)),
        completion_logprobs=tuple(-0.5 for _ in range(token_count)),
        raw_reward=reward,
        answer_reward=answer_reward,
        format_reward=1.0,
        is_finished=True,
    )


class PyTrioBackendTest(unittest.TestCase):
    def test_question_sampler_resume_preserves_order(self):
        sampler = ResumableQuestionSampler(7, seed=42)
        first = sampler.next_indices(5)
        state = sampler.state_dict()
        expected = sampler.next_indices(8)

        restored = ResumableQuestionSampler(7, seed=42)
        restored.load_state_dict(state)

        self.assertEqual(len(first), 5)
        self.assertEqual(restored.next_indices(8), expected)

    def test_zero_grpo_batch_normalizes_each_reward_group(self):
        rollouts = [
            make_rollout(0, 0.0, 0.0),
            make_rollout(0, 1.0, 1.0),
            make_rollout(1, 0.0, 0.0),
            make_rollout(1, 0.0, 0.0),
        ]
        prepared = prepare_zero_grpo_batch(FakeTrio, rollouts)

        self.assertAlmostEqual(prepared.advantages[0], -prepared.advantages[1])
        self.assertEqual(prepared.advantages[2:], (0.0, 0.0))
        self.assertEqual(len(prepared.datums), 2)
        self.assertEqual(prepared.total_completion_tokens, 8)
        self.assertAlmostEqual(prepared.informative_group_rate, 0.5)
        self.assertAlmostEqual(prepared.all_wrong_group_rate, 0.5)

        first = prepared.datums[0]
        np.testing.assert_array_equal(first.model_input, [10, 11, 20])
        np.testing.assert_array_equal(
            first.loss_fn_inputs["target_tokens"], [11, 20, 21]
        )
        np.testing.assert_allclose(first.loss_fn_inputs["logprobs"], [0.0, -0.5, -0.5])
        self.assertEqual(float(first.loss_fn_inputs["advantages"][0]), 0.0)

    def test_clip_kl_batch_keeps_zero_advantage_rollouts_for_kl(self):
        rollouts = [
            make_rollout(0, 0.0, 0.0),
            make_rollout(0, 1.0, 1.0),
            make_rollout(1, 0.0, 0.0),
            make_rollout(1, 0.0, 0.0),
        ]
        references = [(-0.6, -0.6) for _ in rollouts]
        prepared = prepare_clip_kl_batch(FakeTrio, rollouts, references)

        self.assertEqual(len(prepared.datums), 4)
        self.assertEqual(len(prepared.loss_metas), 4)
        self.assertEqual(prepared.advantages[2:], (0.0, 0.0))
        self.assertEqual(prepared.loss_metas[2].reference_logprobs, (-0.6, -0.6))
        np.testing.assert_array_equal(
            prepared.datums[0].loss_fn_inputs["target_tokens"], [11, 20, 21]
        )

    def test_custom_clip_kl_loss_has_clipping_and_reference_penalty(self):
        metas = (
            ClipKLLossMeta(
                sampling_logprobs=(-1.0, -1.0),
                reference_logprobs=(-0.8, -0.8),
                advantage=1.0,
                completion_tokens=2,
            ),
        )
        recorded = {}
        loss_fn = make_clip_kl_loss_fn(
            metas,
            clip_epsilon=0.2,
            kl_beta=0.01,
            metric_recorder=recorded,
        )
        current = torch.tensor([-2.0, -0.5, -0.5], requires_grad=True)
        loss, metrics = loss_fn([object()], [current])
        loss.backward()

        self.assertAlmostEqual(metrics["policy_loss"], -1.2, places=6)
        self.assertGreater(metrics["kl"], 0.0)
        self.assertEqual(metrics["clip_fraction"], 1.0)
        self.assertEqual(recorded, metrics)
        self.assertIsNotNone(current.grad)

    def test_run_state_round_trip(self):
        config = {
            "pytrio": {
                "base_model": "model",
                "rank": 32,
                "train_mlp": True,
                "train_attn": True,
                "train_unembed": False,
            },
            "data": {"path": "data", "test_size": 10},
            "training": {
                "random_seed": 1,
                "loss_type": "grpo_clip_kl",
                "max_prompt_len": 10,
                "max_gen_len": 20,
                "num_questions_per_batch": 2,
                "num_answers_per_question": 4,
                "temperature": 1.0,
                "top_k": -1,
                "top_p": 1.0,
                "skip_unfinished_episodes": False,
            },
            "grpo": {
                "clip_epsilon": 0.2,
                "kl_beta": 0.01,
                "policy_epochs": 2,
                "reference_mode": "lora_base",
            },
            "optimizer": {
                "learning_rate": 1e-5,
                "beta1": 0.9,
                "beta2": 0.999,
                "eps": 1e-8,
                "weight_decay": 0.0,
                "grad_clip_norm": 1.0,
            },
        }
        state = PyTrioRunState(
            step=3,
            run_id="run",
            cloud_checkpoint_uri="trio://checkpoint",
            sampler_state={
                "num_items": 10,
                "seed": 1,
                "epoch": 0,
                "cursor": 6,
            },
            config=config,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.json"
            save_run_state(path, state)
            restored = load_run_state(path)

        self.assertEqual(restored, state)
        validate_resume_config(restored.config, config)

    def test_resume_rejects_structural_change(self):
        saved = {
            "pytrio": {
                "base_model": "model",
                "rank": 32,
                "train_mlp": True,
                "train_attn": True,
                "train_unembed": False,
            },
            "data": {"path": "data", "test_size": 10},
            "training": {
                "random_seed": 1,
                "loss_type": "grpo_clip_kl",
                "max_prompt_len": 10,
                "max_gen_len": 20,
                "num_questions_per_batch": 2,
                "num_answers_per_question": 4,
                "temperature": 1.0,
                "top_k": -1,
                "top_p": 1.0,
                "skip_unfinished_episodes": False,
            },
            "grpo": {
                "clip_epsilon": 0.2,
                "kl_beta": 0.01,
                "policy_epochs": 2,
                "reference_mode": "lora_base",
            },
            "optimizer": {
                "learning_rate": 1e-5,
                "beta1": 0.9,
                "beta2": 0.999,
                "eps": 1e-8,
                "weight_decay": 0.0,
                "grad_clip_norm": 1.0,
            },
        }
        current = {
            **saved,
            "pytrio": {**saved["pytrio"], "rank": 16},
        }
        with self.assertRaisesRegex(ValueError, "pytrio.rank"):
            validate_resume_config(saved, current)


if __name__ == "__main__":
    unittest.main()
