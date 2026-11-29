from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List

import torch


LOSS_TYPES = ("grpo_zero", "grpo_clip_kl", "eg_grpo")


@dataclass(frozen=True)
class PolicyObjectiveConfig:
    loss_type: str = "grpo_zero"
    clip_epsilon: float = 0.2
    kl_beta: float = 0.01
    policy_epochs: int = 2
    reference_mode: str = "old_policy"
    eg_low_fraction: float = 0.2
    eg_high_fraction: float = 0.5
    eg_kappa: float = 1.0

    def validate(self) -> None:
        if self.loss_type not in LOSS_TYPES:
            raise ValueError(f"Unknown loss type: {self.loss_type!r}.")
        if not 0.0 < self.clip_epsilon < 1.0:
            raise ValueError("clip_epsilon must be in (0, 1).")
        if self.kl_beta < 0.0:
            raise ValueError("kl_beta must be non-negative.")
        if self.policy_epochs < 1:
            raise ValueError("policy_epochs must be at least 1.")
        if not 0.0 <= self.eg_low_fraction < 1.0:
            raise ValueError("eg_low_fraction must be in [0, 1).")
        if not 0.0 < self.eg_high_fraction <= 1.0:
            raise ValueError("eg_high_fraction must be in (0, 1].")
        if self.eg_low_fraction + self.eg_high_fraction > 1.0:
            raise ValueError("EG-GRPO low and high fractions may not overlap.")
        if not 0.0 < self.eg_kappa <= 1.0:
            raise ValueError("eg_kappa must be in (0, 1].")


def estimate_reverse_kl(
    log_probs: torch.Tensor, reference_log_probs: torch.Tensor
) -> torch.Tensor:
    """GRPO's non-negative sampled-token estimator of KL(policy || reference)."""

    log_ratio = reference_log_probs - log_probs
    return torch.exp(log_ratio) - log_ratio - 1.0


def clipped_surrogate(
    log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    clip_epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    ratio = torch.exp(log_probs - old_log_probs)
    clipped_ratio = ratio.clamp(1.0 - clip_epsilon, 1.0 + clip_epsilon)
    objective = torch.minimum(ratio * advantages, clipped_ratio * advantages)
    clipped = (ratio - 1.0).abs() > clip_epsilon
    return objective, clipped


def build_entropy_guided_advantages(
    entropies: List[torch.Tensor],
    sequence_advantages: List[float],
    *,
    vocab_size: int,
    low_fraction: float,
    high_fraction: float,
    kappa: float,
) -> tuple[List[torch.Tensor], dict]:
    """Construct the per-token advantages from the EG-GRPO paper."""

    if len(entropies) != len(sequence_advantages):
        raise ValueError("Entropy and advantage lists must have the same length.")
    log_vocab_size = math.log(vocab_size)
    normalized_entropies = [
        entropy.detach().float().clamp_min(0.0) / log_vocab_size
        for entropy in entropies
    ]
    reward_masks = []
    high_masks = []
    low_mass = 0.0
    high_entropy_mass = 0.0
    total_tokens = 0
    total_low_tokens = 0
    total_high_tokens = 0

    for entropy, advantage in zip(normalized_entropies, sequence_advantages):
        token_count = int(entropy.numel())
        total_tokens += token_count
        reward_mask = torch.ones(token_count, dtype=torch.float32)
        high_mask = torch.zeros(token_count, dtype=torch.float32)
        if token_count:
            low_count = int(math.floor(token_count * low_fraction))
            high_count = int(math.floor(token_count * high_fraction))
            if high_fraction > 0.0:
                high_count = max(1, high_count)
            high_count = min(high_count, token_count)
            low_count = min(low_count, token_count - high_count)
            order = torch.argsort(entropy)
            if low_count:
                reward_mask[order[:low_count]] = 0.0
            if high_count:
                high_mask[order[-high_count:]] = 1.0
            total_low_tokens += low_count
            total_high_tokens += high_count
            low_mass += abs(float(advantage)) * low_count / token_count
            high_entropy_mass += float((entropy * high_mask).sum()) / token_count
        reward_masks.append(reward_mask)
        high_masks.append(high_mask)

    entropy_bonus_scale = (
        kappa * low_mass / high_entropy_mass if high_entropy_mass > 0.0 else 0.0
    )
    token_advantages = []
    for entropy, reward_mask, high_mask, advantage in zip(
        normalized_entropies,
        reward_masks,
        high_masks,
        sequence_advantages,
    ):
        token_advantages.append(
            reward_mask * float(advantage)
            + high_mask * entropy * entropy_bonus_scale
        )

    return token_advantages, {
        "eg_entropy_bonus_scale": entropy_bonus_scale,
        "eg_low_token_fraction": (
            total_low_tokens / total_tokens if total_tokens else 0.0
        ),
        "eg_high_token_fraction": (
            total_high_tokens / total_tokens if total_tokens else 0.0
        ),
    }
