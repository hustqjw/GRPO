from __future__ import annotations

import dataclasses
import gc
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, ContextManager, List, Optional

import numpy as np
import torch

from grpo_core.data.types import Episode, MiniBatch
from grpo_core.training.objectives import (
    PolicyObjectiveConfig,
    build_entropy_guided_advantages,
    clipped_surrogate,
    estimate_reverse_kl,
)
if TYPE_CHECKING:
    from grpo_core.models.qwen2 import Transformer
    from grpo_core.models.tokenizer import Tokenizer


@dataclass(frozen=True)
class TokenStatistics:
    old_log_probs: torch.Tensor
    reference_log_probs: torch.Tensor
    entropy: torch.Tensor


@torch.no_grad()
def rollout(
    model: Transformer,
    batch: MiniBatch,
    tokenizer: Tokenizer,
    max_gen_len: int,
    num_answer_per_question: int,
    reward_function: Callable,
    device: torch.device,
    dtype: torch.dtype,
) -> List[Episode]:
    end_token = tokenizer.eos_token
    end_token_id = tokenizer.eos_token_id
    pad_token_id = tokenizer.pad_token_id
    prefix_token_ids = batch.prefix_token_ids
    bsz = len(batch.prefix) * num_answer_per_question
    min_prompt_len = min(len(t) for t in prefix_token_ids)
    max_prompt_len = max(len(t) for t in prefix_token_ids)
    total_len = max_gen_len + max_prompt_len
    # The preceding policy update can leave large inactive allocator segments.
    # Release them before reserving the static KV cache for the next rollout.
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    try:
        model.init_kv_cache(
            max_batch_size=bsz,
            max_seq_len=total_len,
            device=device,
            dtype=dtype,
        )
        tokens = torch.full(
            (bsz, total_len), pad_token_id, dtype=torch.long, device=device
        )
        for k, t in enumerate(prefix_token_ids):
            offset = k * num_answer_per_question
            for i in range(num_answer_per_question):
                tokens[offset + i, : len(t)] = torch.tensor(
                    t, dtype=torch.long, device=device
                )

        prev_pos = 0
        input_text_mask = tokens != pad_token_id
        assert min_prompt_len < total_len
        is_finished = torch.zeros((bsz,), dtype=torch.bool, device=device)
        for cur_pos in range(min_prompt_len, total_len):
            print(
                f"\r* Generating trajectories: {cur_pos-min_prompt_len:>4d}/{total_len-min_prompt_len:>4d}",
                flush=True,
                end="",
            )
            with torch.autocast(device_type=device.type, dtype=dtype):
                logits = model.inference(tokens[:, prev_pos:cur_pos], prev_pos)
            probs = torch.softmax(logits[:, -1], dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            next_token = next_token.reshape(-1)
            next_token = torch.where(
                input_text_mask[:, cur_pos], tokens[:, cur_pos], next_token
            )
            # Finished rollouts are padded for the rest of the batch generation.
            next_token = torch.where(is_finished, pad_token_id, next_token)
            tokens[:, cur_pos] = next_token
            if end_token_id is not None:
                is_end_token = next_token == end_token_id
                is_generated_token = ~input_text_mask[:, cur_pos]
                is_finished = is_finished | (is_end_token & is_generated_token)
            prev_pos = cur_pos
            if is_finished.all():
                break
        is_finished_list = is_finished.tolist()
        tokens_list = tokens.tolist()
    finally:
        model.del_kv_cache()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # prepare the output episodes
    episodes = []
    for i in range(bsz // num_answer_per_question):
        for j in range(num_answer_per_question):
            idx = i * num_answer_per_question + j
            generated_token_ids = tokens_list[idx][len(batch.prefix_token_ids[i]) :]
            # remove padding tokens
            if pad_token_id in generated_token_ids:
                generated_token_ids = generated_token_ids[
                    : generated_token_ids.index(pad_token_id)
                ]
            generated_text = tokenizer.detokenize(generated_token_ids)
            rewards = reward_function(
                response=generated_text,
                numbers=batch.numbers[i],
                target=batch.target[i],
                end_token=end_token,
            )
            episode = Episode(
                prefix=batch.prefix[i],
                text=batch.prefix[i] + generated_text,
                prefix_token_ids=batch.prefix_token_ids[i],
                prefix_tokens=batch.prefix_tokens[i],
                generated_token_ids=generated_token_ids,
                is_finished=is_finished_list[idx],
                reward=rewards["reward"],
                reward_info=rewards["reward_info"],
            )
            episodes.append(episode)
    # clear the output line
    print("\r", end=" " * 100, flush=True)
    return episodes


def normalize_rewards_per_group(episodes: List[Episode]) -> List[Episode]:
    """Normalize rewards per group. A group is defined by the prefix."""
    groups = defaultdict(list)
    for episode in episodes:
        groups[tuple(episode.prefix)].append(episode)
    output = []
    for group in groups.values():
        group_rewards = [item.reward for item in group]
        mean_reward = np.mean(group_rewards)
        std_reward = np.std(group_rewards)
        for episode in group:
            normalized_reward = (episode.reward - mean_reward) / (std_reward + 1e-4)
            episode = dataclasses.replace(episode, reward=normalized_reward)
            output.append(episode)
    return output


def compute_entropy(logits: torch.Tensor) -> torch.Tensor:
    probs = torch.nn.functional.softmax(logits, dim=-1)
    entropy = torch.logsumexp(logits, dim=-1) - torch.sum(probs * logits, dim=-1)
    return entropy


def _collate_policy_batch(batch_episodes, pad_token_id, device):
    batch_lengths = [
        len(episode.prefix_token_ids) + len(episode.generated_token_ids)
        for episode in batch_episodes
    ]
    batch_max_length = max(batch_lengths)
    batch_token_ids = [
        episode.prefix_token_ids
        + episode.generated_token_ids
        + [pad_token_id] * (batch_max_length - batch_lengths[index])
        for index, episode in enumerate(batch_episodes)
    ]
    batch_masks = [
        [0] * len(episode.prefix_token_ids)
        + [1] * len(episode.generated_token_ids)
        + [0] * (batch_max_length - batch_lengths[index])
        for index, episode in enumerate(batch_episodes)
    ]
    token_ids = torch.tensor(batch_token_ids, device=device, dtype=torch.long)
    masks = torch.tensor(batch_masks, device=device, dtype=torch.bool)
    return token_ids, masks[:, 1:]


def _forward_policy(model, token_ids, device, dtype):
    autocast_context = (
        torch.autocast(device_type=device.type, dtype=dtype)
        if dtype != torch.float32
        else nullcontext()
    )
    with autocast_context:
        input_token_ids = token_ids[:, :-1]
        target_token_ids = token_ids[:, 1:]
        logits = model.forward(input_token_ids).float()
    log_probs = torch.log_softmax(logits, dim=-1)
    chosen_log_probs = torch.gather(
        log_probs, dim=-1, index=target_token_ids.unsqueeze(-1)
    ).squeeze(-1)
    entropy = compute_entropy(logits)
    return chosen_log_probs, entropy


def _extract_response_values(values, target_masks):
    return [
        values[row][target_masks[row]].detach().float().cpu()
        for row in range(values.shape[0])
    ]


def _pad_response_values(response_values, target_masks, device):
    output = torch.zeros(target_masks.shape, dtype=torch.float32, device=device)
    for row, values in enumerate(response_values):
        output[row][target_masks[row]] = values.to(device=device)
    return output


@torch.no_grad()
def collect_token_statistics(
    model,
    episodes,
    micro_batch_size,
    pad_token_id,
    device,
    dtype,
    reference_context: Optional[Callable[[], ContextManager]] = None,
):
    statistics: List[TokenStatistics] = []
    for start in range(0, len(episodes), micro_batch_size):
        batch_episodes = episodes[start : start + micro_batch_size]
        token_ids, target_masks = _collate_policy_batch(
            batch_episodes, pad_token_id, device
        )
        old_log_probs, entropy = _forward_policy(
            model, token_ids, device=device, dtype=dtype
        )
        old_values = _extract_response_values(old_log_probs, target_masks)
        entropy_values = _extract_response_values(entropy, target_masks)

        if reference_context is None:
            reference_values = [value.clone() for value in old_values]
        else:
            with reference_context():
                reference_log_probs, _ = _forward_policy(
                    model, token_ids, device=device, dtype=dtype
                )
            reference_values = _extract_response_values(
                reference_log_probs, target_masks
            )

        statistics.extend(
            TokenStatistics(old, reference, token_entropy)
            for old, reference, token_entropy in zip(
                old_values, reference_values, entropy_values
            )
        )
        del token_ids, old_log_probs, entropy
        if reference_context is not None:
            del reference_log_probs
    return statistics


def _group_training_metrics(episodes):
    groups = defaultdict(list)
    for episode in episodes:
        groups[episode.prefix].append(
            (
                float(episode.reward),
                float(episode.reward_info.get("answer_reward", 0.0)),
            )
        )
    if not groups:
        return {
            "informative_group_rate": 0.0,
            "all_correct_group_rate": 0.0,
            "all_wrong_group_rate": 0.0,
        }
    informative = 0
    all_correct = 0
    all_wrong = 0
    for group in groups.values():
        rewards = [item[0] for item in group]
        answer_rewards = [item[1] for item in group]
        if max(rewards) != min(rewards):
            informative += 1
        if all(reward > 0.0 for reward in answer_rewards):
            all_correct += 1
        if all(reward <= 0.0 for reward in answer_rewards):
            all_wrong += 1
    count = len(groups)
    return {
        "informative_group_rate": informative / count,
        "all_correct_group_rate": all_correct / count,
        "all_wrong_group_rate": all_wrong / count,
    }


def _update_grpo_zero(
    model,
    optimizer,
    episodes,
    micro_batch_size,
    pad_token_id,
    max_grad_norm,
    device,
    dtype,
):
    num_target_tokens = sum(len(episode.generated_token_ids) for episode in episodes)
    if num_target_tokens == 0:
        raise ValueError("The batch contains no generated tokens.")
    entropy = 0.0
    loss = None
    for start in range(0, len(episodes), micro_batch_size):
        print(
            f"\r* Computing policy gradient: {start:>2d}/{len(episodes):>2d}",
            flush=True,
            end="",
        )
        batch_episodes = episodes[start : start + micro_batch_size]
        token_ids, target_masks = _collate_policy_batch(
            batch_episodes, pad_token_id, device
        )
        batch_advantages = torch.tensor(
            [episode.reward for episode in batch_episodes],
            device=device,
            dtype=torch.float32,
        )
        log_probs, token_entropy = _forward_policy(
            model, token_ids, device=device, dtype=dtype
        )
        with torch.no_grad():
            entropy = entropy + (token_entropy * target_masks).sum() / num_target_tokens
        objective = log_probs * batch_advantages[:, None]
        objective = (objective * target_masks).sum() / num_target_tokens
        loss = -objective
        loss.backward()

    grad_norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), max_norm=max_grad_norm
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return {
        "loss": loss.item(),
        "policy_loss": loss.item(),
        "kl": 0.0,
        "clip_fraction": 0.0,
        "grad_norm": grad_norm.item(),
        "entropy": entropy.item(),
        "policy_epochs": 1,
    }


def update_policy(
    model,
    optimizer,
    episodes: List[Episode],
    micro_batch_size: int,
    pad_token_id: int,
    max_grad_norm: float,
    device: torch.device,
    dtype: torch.dtype,
    objective_config: Optional[PolicyObjectiveConfig] = None,
    reference_context: Optional[Callable[[], ContextManager]] = None,
):
    """Update the policy using the selected GRPO-family objective."""
    objective_config = objective_config or PolicyObjectiveConfig()
    objective_config.validate()
    group_metrics = _group_training_metrics(episodes)
    episodes = normalize_rewards_per_group(episodes)
    episodes.sort(key=lambda x: len(x.prefix_token_ids) + len(x.generated_token_ids))
    if not episodes:
        raise ValueError("No episodes remain after filtering.")

    if objective_config.loss_type == "grpo_zero":
        results = _update_grpo_zero(
            model,
            optimizer,
            episodes,
            micro_batch_size,
            pad_token_id,
            max_grad_norm,
            device,
            dtype,
        )
        results.update(group_metrics)
        return results

    token_statistics = collect_token_statistics(
        model,
        episodes,
        micro_batch_size,
        pad_token_id,
        device,
        dtype,
        reference_context=reference_context,
    )
    old_entropies = [item.entropy for item in token_statistics]
    all_entropy = torch.cat(old_entropies) if old_entropies else torch.empty(0)
    entropy_metrics = {}
    for percentile, quantile in (("p50", 0.5), ("p80", 0.8), ("p95", 0.95)):
        entropy_metrics[f"entropy_{percentile}"] = (
            float(torch.quantile(all_entropy, quantile))
            if all_entropy.numel()
            else 0.0
        )
    entropy_metrics["entropy_max"] = (
        float(all_entropy.max()) if all_entropy.numel() else 0.0
    )

    eg_advantages: Optional[List[torch.Tensor]] = None
    eg_metrics = {
        "eg_entropy_bonus_scale": 0.0,
        "eg_low_token_fraction": 0.0,
        "eg_high_token_fraction": 0.0,
    }
    if objective_config.loss_type == "eg_grpo":
        eg_advantages, eg_metrics = build_entropy_guided_advantages(
            old_entropies,
            [float(episode.reward) for episode in episodes],
            vocab_size=model.vocab_size,
            low_fraction=objective_config.eg_low_fraction,
            high_fraction=objective_config.eg_high_fraction,
            kappa=objective_config.eg_kappa,
        )

    policy_epochs = (
        objective_config.policy_epochs
        if objective_config.loss_type == "grpo_clip_kl"
        else 1
    )
    metric_sums: defaultdict[str, float] = defaultdict(float)
    grad_norm = torch.tensor(0.0)
    for policy_epoch in range(policy_epochs):
        epoch_policy_loss = 0.0
        epoch_kl = 0.0
        epoch_entropy = 0.0
        epoch_clipped = 0.0
        epoch_tokens = 0
        optimizer.zero_grad(set_to_none=True)
        for start in range(0, len(episodes), micro_batch_size):
            print(
                f"\r* Computing {objective_config.loss_type} epoch "
                f"{policy_epoch + 1}/{policy_epochs}: {start:>2d}/{len(episodes):>2d}",
                flush=True,
                end="",
            )
            stop = min(start + micro_batch_size, len(episodes))
            batch_episodes = episodes[start:stop]
            batch_statistics = token_statistics[start:stop]
            token_ids, target_masks = _collate_policy_batch(
                batch_episodes, pad_token_id, device
            )
            log_probs, token_entropy = _forward_policy(
                model, token_ids, device=device, dtype=dtype
            )
            old_log_probs = _pad_response_values(
                [item.old_log_probs for item in batch_statistics],
                target_masks,
                device,
            )
            reference_log_probs = _pad_response_values(
                [item.reference_log_probs for item in batch_statistics],
                target_masks,
                device,
            )
            # Keep ratios finite outside response positions before masking.
            old_log_probs = torch.where(
                target_masks, old_log_probs, log_probs.detach()
            )
            reference_log_probs = torch.where(
                target_masks, reference_log_probs, log_probs.detach()
            )
            token_counts = target_masks.sum(dim=1).clamp_min(1)

            if objective_config.loss_type == "grpo_clip_kl":
                sequence_advantages = torch.tensor(
                    [episode.reward for episode in batch_episodes],
                    device=device,
                    dtype=torch.float32,
                )[:, None]
                surrogate, clipped = clipped_surrogate(
                    log_probs,
                    old_log_probs,
                    sequence_advantages,
                    objective_config.clip_epsilon,
                )
                sequence_policy_loss = -(
                    surrogate * target_masks
                ).sum(dim=1) / token_counts
                epoch_clipped += float((clipped * target_masks).sum())
            else:
                assert eg_advantages is not None
                batch_eg_advantages = _pad_response_values(
                    eg_advantages[start:stop], target_masks, device
                )
                sequence_policy_loss = -(
                    log_probs * batch_eg_advantages * target_masks
                ).sum(dim=1) / token_counts

            token_kl = estimate_reverse_kl(log_probs, reference_log_probs)
            sequence_kl = (token_kl * target_masks).sum(dim=1) / token_counts
            batch_loss = (
                sequence_policy_loss
                + objective_config.kl_beta * sequence_kl
            ).sum() / len(episodes)
            batch_loss.backward()

            batch_token_count = int(target_masks.sum())
            epoch_tokens += batch_token_count
            epoch_policy_loss += float(sequence_policy_loss.detach().sum())
            epoch_kl += float(sequence_kl.detach().sum())
            epoch_entropy += float((token_entropy.detach() * target_masks).sum())

        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=max_grad_norm
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        metric_sums["policy_loss"] += epoch_policy_loss / len(episodes)
        metric_sums["kl"] += epoch_kl / len(episodes)
        metric_sums["entropy"] += epoch_entropy / max(epoch_tokens, 1)
        metric_sums["clip_fraction"] += epoch_clipped / max(epoch_tokens, 1)

    results = {
        "loss": (
            metric_sums["policy_loss"]
            + objective_config.kl_beta * metric_sums["kl"]
        )
        / policy_epochs,
        "policy_loss": metric_sums["policy_loss"] / policy_epochs,
        "kl": metric_sums["kl"] / policy_epochs,
        "clip_fraction": metric_sums["clip_fraction"] / policy_epochs,
        "grad_norm": float(grad_norm),
        "entropy": metric_sums["entropy"] / policy_epochs,
        "policy_epochs": policy_epochs,
    }
    results.update(group_metrics)
    results.update(entropy_metrics)
    results.update(eg_metrics)
    return results
