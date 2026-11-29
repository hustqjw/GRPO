import copy
import tempfile
import unittest
from pathlib import Path

import torch

from grpo_core.training.checkpointing import (
    ResumableRandomSampler,
    load_training_checkpoint,
    save_training_checkpoint,
)
from grpo_core.training.objectives import (
    PolicyObjectiveConfig,
    build_entropy_guided_advantages,
    clipped_surrogate,
    estimate_reverse_kl,
)
from grpo_core.data.types import Episode
from grpo_core.training.grpo import update_policy
from grpo_core.training.lora import (
    LoRAConfig,
    adapters_disabled,
    inject_lora,
    lora_state_dict,
    load_lora_state_dict,
)
from grpo_core.cli.train import _apply_config_defaults, _checkpoint_filename
from grpo_core.training.optimizer import MemoryEfficientAdamW


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(4, 3)

    def forward(self, inputs):
        return self.proj(inputs)


class ToyLanguageModel(torch.nn.Module):
    def __init__(self, vocab_size=8, hidden_size=6):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding = torch.nn.Embedding(vocab_size, hidden_size)
        self.output = torch.nn.Linear(hidden_size, vocab_size)

    def forward(self, token_ids):
        return self.output(self.embedding(token_ids))


class ObjectiveTest(unittest.TestCase):
    def test_checkpoint_names_are_unique_for_all_loss_and_tuning_pairs(self):
        names = set()
        for loss_type in ("grpo_zero", "grpo_clip_kl", "eg_grpo"):
            for tuning_method in ("full", "lora"):
                config = {
                    "training": {
                        "loss_type": loss_type,
                        "tuning_method": tuning_method,
                    }
                }
                _apply_config_defaults(config)
                names.add(_checkpoint_filename(config, 3200))
        self.assertEqual(len(names), 6)

    def test_clipped_surrogate_limits_probability_ratio(self):
        old_log_probs = torch.zeros(2)
        new_log_probs = torch.log(torch.tensor([2.0, 0.5]))
        advantages = torch.tensor([1.0, -1.0])
        objective, clipped = clipped_surrogate(
            new_log_probs,
            old_log_probs,
            advantages,
            clip_epsilon=0.2,
        )
        torch.testing.assert_close(objective, torch.tensor([1.2, -0.8]))
        self.assertTrue(bool(clipped.all()))

    def test_reverse_kl_is_zero_for_identical_policies(self):
        log_probs = torch.tensor([-0.2, -1.5, -3.0])
        torch.testing.assert_close(
            estimate_reverse_kl(log_probs, log_probs),
            torch.zeros_like(log_probs),
        )

    def test_entropy_guidance_masks_low_and_bonuses_high_tokens(self):
        entropy = torch.arange(1, 11, dtype=torch.float32)
        advantages, metrics = build_entropy_guided_advantages(
            [entropy],
            [1.0],
            vocab_size=1000,
            low_fraction=0.2,
            high_fraction=0.5,
            kappa=1.0,
        )
        token_advantage = advantages[0]
        torch.testing.assert_close(token_advantage[:2], torch.zeros(2))
        torch.testing.assert_close(token_advantage[2:5], torch.ones(3))
        self.assertTrue(bool((token_advantage[5:] > 1.0).all()))
        self.assertAlmostEqual(metrics["eg_low_token_fraction"], 0.2)
        self.assertAlmostEqual(metrics["eg_high_token_fraction"], 0.5)

    def test_all_objectives_run_end_to_end(self):
        def make_episodes():
            return [
                Episode(
                    prefix="question",
                    text="",
                    prefix_token_ids=[1, 2],
                    prefix_tokens=[],
                    generated_token_ids=[3, 4],
                    is_finished=True,
                    reward=reward,
                    reward_info={},
                )
                for reward in (1.0, 0.0)
            ]

        for loss_type in ("grpo_zero", "grpo_clip_kl", "eg_grpo"):
            torch.manual_seed(17)
            model = ToyLanguageModel()
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
            results = update_policy(
                model=model,
                optimizer=optimizer,
                episodes=make_episodes(),
                micro_batch_size=1,
                pad_token_id=0,
                max_grad_norm=1.0,
                device=torch.device("cpu"),
                dtype=torch.float32,
                objective_config=PolicyObjectiveConfig(
                    loss_type=loss_type,
                    policy_epochs=2,
                ),
            )
            self.assertTrue(torch.isfinite(torch.tensor(results["loss"])))
            self.assertIn("informative_group_rate", results)
            self.assertEqual(
                results["policy_epochs"],
                2 if loss_type == "grpo_clip_kl" else 1,
            )


class LoRATest(unittest.TestCase):
    def test_injection_freezes_base_and_disable_restores_base_output(self):
        torch.manual_seed(5)
        model = ToyModel()
        inputs = torch.randn(2, 4)
        base_output = model(inputs).detach()
        replaced = inject_lora(
            model,
            LoRAConfig(rank=2, alpha=4, target_modules=("proj",)),
        )
        self.assertEqual(replaced, ["proj"])
        self.assertEqual(
            {name for name, parameter in model.named_parameters() if parameter.requires_grad},
            {"proj.lora_A", "proj.lora_B"},
        )
        with adapters_disabled(model):
            torch.testing.assert_close(model(inputs), base_output)

    def test_adapter_state_round_trip(self):
        torch.manual_seed(7)
        model = ToyModel()
        base_state = copy.deepcopy(model.state_dict())
        config = LoRAConfig(rank=2, alpha=4, target_modules=("proj",))
        inject_lora(model, config)
        with torch.no_grad():
            model.proj.lora_B.add_(0.25)
        expected = model(torch.randn(2, 4))
        adapter_state = copy.deepcopy(lora_state_dict(model))

        restored = ToyModel()
        restored.load_state_dict(base_state)
        inject_lora(restored, config)
        load_lora_state_dict(restored, adapter_state)
        torch.testing.assert_close(
            restored(torch.randn(2, 4, generator=torch.Generator().manual_seed(11))),
            model(torch.randn(2, 4, generator=torch.Generator().manual_seed(11))),
        )
        self.assertEqual(set(adapter_state), {"proj.lora_A", "proj.lora_B"})
        self.assertEqual(expected.shape, (2, 3))

    def test_lora_checkpoint_restores_adapter_and_optimizer(self):
        torch.manual_seed(13)
        base_model = ToyModel()
        base_state = copy.deepcopy(base_model.state_dict())
        lora_config = LoRAConfig(rank=2, alpha=4, target_modules=("proj",))
        inject_lora(base_model, lora_config)
        optimizer = MemoryEfficientAdamW(
            (parameter for parameter in base_model.parameters() if parameter.requires_grad),
            lr=0.01,
            enabled=True,
            pin_memory=False,
        )
        base_model(torch.randn(3, 4)).sum().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        expected_adapter = copy.deepcopy(lora_state_dict(base_model))

        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint_path = Path(temporary_directory) / "adapter.pt"
            save_training_checkpoint(
                checkpoint_path,
                model=base_model,
                optimizer=optimizer,
                sampler=ResumableRandomSampler(range(5), seed=1),
                step=4,
                config={"training": {"tuning_method": "lora"}},
                training_metadata={"lora": lora_config.to_dict()},
                tuning_method="lora",
            )
            payload = torch.load(checkpoint_path, weights_only=True)
            self.assertIn("adapter_state_dict", payload)
            self.assertNotIn("model_state_dict", payload)

            restored = ToyModel()
            restored.load_state_dict(base_state)
            inject_lora(restored, lora_config)
            restored_optimizer = MemoryEfficientAdamW(
                (parameter for parameter in restored.parameters() if parameter.requires_grad),
                lr=1.0,
                enabled=True,
                pin_memory=False,
            )
            resume_state = load_training_checkpoint(
                checkpoint_path,
                model=restored,
                optimizer=restored_optimizer,
                sampler=ResumableRandomSampler(range(5), seed=1),
            )

        self.assertTrue(resume_state.exact)
        self.assertEqual(resume_state.tuning_method, "lora")
        for key, expected in expected_adapter.items():
            torch.testing.assert_close(lora_state_dict(restored)[key], expected)
        self.assertEqual(restored_optimizer.param_groups[0]["lr"], 0.01)


if __name__ == "__main__":
    unittest.main()
