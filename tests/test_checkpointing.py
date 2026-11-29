import random
import tempfile
import unittest
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from grpo_core.training.checkpointing import (
    ResumableRandomSampler,
    load_training_checkpoint,
    save_training_checkpoint,
    validate_resume_config,
)
from grpo_core.training.optimizer import MemoryEfficientAdamW


class CheckpointingTest(unittest.TestCase):
    def test_sampler_restores_remaining_order(self):
        sampler = ResumableRandomSampler(range(17), seed=42)
        consumed = list(islice(iter(sampler), 5))
        state = sampler.state_dict()
        expected_remaining = list(iter(sampler))

        restored = ResumableRandomSampler(range(17), seed=999)
        restored.load_state_dict(state)

        self.assertEqual(len(consumed), 5)
        self.assertEqual(list(iter(restored)), expected_remaining)

    def test_full_checkpoint_restores_training_state(self):
        random.seed(7)
        np.random.seed(7)
        torch.manual_seed(7)

        model = torch.nn.Linear(3, 2)
        optimizer = MemoryEfficientAdamW(
            model.parameters(), lr=0.05, enabled=True, pin_memory=False
        )
        inputs = torch.tensor([[1.0, 2.0, 3.0]])
        model(inputs).sum().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        sampler = ResumableRandomSampler(range(13), seed=123)
        list(islice(iter(sampler), 4))
        saved_model_state = {
            key: value.detach().clone() for key, value in model.state_dict().items()
        }
        saved_optimizer_state = optimizer.state_dict()

        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint_path = Path(temporary_directory) / "ckpt_000007.pt"
            save_training_checkpoint(
                checkpoint_path,
                model=model,
                optimizer=optimizer,
                sampler=sampler,
                step=7,
                config={"training": {"learning_rate": 0.05}},
                run_metadata={"run_id": "test-run"},
            )

            expected_python = random.random()
            expected_numpy = float(np.random.random())
            expected_torch = torch.rand(4)
            expected_remaining_indices = list(iter(sampler))

            restored_model = torch.nn.Linear(3, 2)
            restored_optimizer = MemoryEfficientAdamW(
                restored_model.parameters(),
                lr=1.0,
                enabled=True,
                pin_memory=False,
            )
            restored_sampler = ResumableRandomSampler(range(13), seed=999)
            resume_state = load_training_checkpoint(
                checkpoint_path,
                model=restored_model,
                optimizer=restored_optimizer,
                sampler=restored_sampler,
            )

        self.assertEqual(resume_state.step, 7)
        self.assertTrue(resume_state.exact)
        self.assertEqual(resume_state.run_metadata["run_id"], "test-run")
        for key, expected in saved_model_state.items():
            torch.testing.assert_close(restored_model.state_dict()[key], expected)

        restored_optimizer_state = restored_optimizer.state_dict()
        self.assertEqual(
            restored_optimizer_state["param_groups"][0]["lr"],
            saved_optimizer_state["param_groups"][0]["lr"],
        )
        for parameter_id, expected_state in saved_optimizer_state["state"].items():
            actual_state = restored_optimizer_state["state"][parameter_id]
            torch.testing.assert_close(actual_state["exp_avg"], expected_state["exp_avg"])
            torch.testing.assert_close(
                actual_state["exp_avg_sq"], expected_state["exp_avg_sq"]
            )

        self.assertEqual(list(iter(restored_sampler)), expected_remaining_indices)
        self.assertEqual(random.random(), expected_python)
        self.assertEqual(float(np.random.random()), expected_numpy)
        torch.testing.assert_close(torch.rand(4), expected_torch)

        for candidate_model, candidate_optimizer in (
            (model, optimizer),
            (restored_model, restored_optimizer),
        ):
            candidate_optimizer.zero_grad(set_to_none=True)
            candidate_model(inputs).square().sum().backward()
            candidate_optimizer.step()
        for expected_parameter, actual_parameter in zip(
            model.parameters(), restored_model.parameters()
        ):
            torch.testing.assert_close(actual_parameter, expected_parameter)

        for parameter_state in restored_optimizer.state.values():
            self.assertEqual(parameter_state["exp_avg"].device.type, "cpu")
            self.assertEqual(parameter_state["exp_avg"].dtype, torch.float32)
            self.assertEqual(parameter_state["exp_avg_sq"].device.type, "cpu")
            self.assertEqual(parameter_state["exp_avg_sq"].dtype, torch.float32)

    def test_legacy_checkpoint_is_loaded_as_warm_start(self):
        model = torch.nn.Linear(2, 1)
        sampler = ResumableRandomSampler(range(5), seed=1)
        optimizer = MemoryEfficientAdamW(
            model.parameters(), enabled=True, pin_memory=False
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint_path = Path(temporary_directory) / "ckpt_001800.pt"
            torch.save(model.state_dict(), checkpoint_path)
            restored_model = torch.nn.Linear(2, 1)
            with self.assertWarnsRegex(UserWarning, "legacy weights-only"):
                resume_state = load_training_checkpoint(
                    checkpoint_path,
                    model=restored_model,
                    optimizer=optimizer,
                    sampler=sampler,
                )

        self.assertEqual(resume_state.step, 1800)
        self.assertFalse(resume_state.exact)

    def test_standard_adamw_state_is_restored(self):
        torch.manual_seed(21)
        model = torch.nn.Linear(2, 1)
        optimizer = MemoryEfficientAdamW(
            model.parameters(), lr=0.01, enabled=False
        )
        inputs = torch.tensor([[2.0, -1.0]])
        model(inputs).sum().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint_path = Path(temporary_directory) / "ckpt_000001.pt"
            sampler = ResumableRandomSampler(range(4), seed=5)
            save_training_checkpoint(
                checkpoint_path,
                model=model,
                optimizer=optimizer,
                sampler=sampler,
                step=1,
                config={},
            )
            restored_model = torch.nn.Linear(2, 1)
            restored_optimizer = MemoryEfficientAdamW(
                restored_model.parameters(), lr=1.0, enabled=False
            )
            load_training_checkpoint(
                checkpoint_path,
                model=restored_model,
                optimizer=restored_optimizer,
                sampler=ResumableRandomSampler(range(4), seed=5),
            )

        for candidate_model, candidate_optimizer in (
            (model, optimizer),
            (restored_model, restored_optimizer),
        ):
            candidate_model(inputs).square().sum().backward()
            candidate_optimizer.step()
        for expected_parameter, actual_parameter in zip(
            model.parameters(), restored_model.parameters()
        ):
            torch.testing.assert_close(actual_parameter, expected_parameter)

    def test_exact_resume_rejects_trajectory_changing_config(self):
        saved_config = {
            "model": {"dtype": "bfloat16"},
            "data": {"path": "data", "test_size": 128},
            "training": {
                "max_gen_len": 1024,
                "batch_size": 256,
                "num_questions_per_batch": 32,
                "micro_batch_size": 2,
                "max_grad_norm": 1.0,
                "skip_unfinished_episodes": False,
                "memory_efficient_adamw": True,
            },
        }
        current_config = {
            **saved_config,
            "training": {
                **saved_config["training"],
                "num_questions_per_batch": 16,
            },
        }

        with self.assertRaisesRegex(ValueError, "num_questions_per_batch"):
            validate_resume_config(saved_config, current_config)


if __name__ == "__main__":
    unittest.main()
