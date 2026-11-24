import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pytrio_backend import (
    PyTrioRunState,
    RemoteRollout,
    ResumableQuestionSampler,
    load_run_state,
    prepare_zero_grpo_batch,
    save_run_state,
    validate_resume_config,
)
from train_pytrio import _load_environment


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
    def test_dotenv_loads_without_overriding_shell_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            env_path = Path(directory) / ".env"
            env_path.write_text(
                "GRPO_TEST_EXISTING=from-file\nGRPO_TEST_LOADED=loaded\n",
                encoding="utf-8",
            )
            with patch.dict(
                os.environ,
                {"GRPO_TEST_EXISTING": "from-shell"},
                clear=False,
            ):
                loaded_path = _load_environment(
                    Path(directory) / "config.yaml", env_path
                )
                self.assertEqual(loaded_path, env_path.resolve())
                self.assertEqual(os.environ["GRPO_TEST_EXISTING"], "from-shell")
                self.assertEqual(os.environ["GRPO_TEST_LOADED"], "loaded")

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
                "max_prompt_len": 10,
                "max_gen_len": 20,
                "num_questions_per_batch": 2,
                "num_answers_per_question": 4,
                "temperature": 1.0,
                "top_k": -1,
                "top_p": 1.0,
                "skip_unfinished_episodes": False,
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
                "max_prompt_len": 10,
                "max_gen_len": 20,
                "num_questions_per_batch": 2,
                "num_answers_per_question": 4,
                "temperature": 1.0,
                "top_k": -1,
                "top_p": 1.0,
                "skip_unfinished_episodes": False,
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
