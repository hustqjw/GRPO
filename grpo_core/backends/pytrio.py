from __future__ import annotations

import json
import os
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

PYTRIO_STATE_VERSION = 1


@dataclass(frozen=True)
class CountdownExample:
    index: int
    numbers: tuple[int, ...]
    target: int


@dataclass(frozen=True)
class RemoteRollout:
    group_id: int
    prompt_text: str
    prompt_tokens: tuple[int, ...]
    completion_text: str
    completion_tokens: tuple[int, ...]
    completion_logprobs: tuple[float, ...]
    raw_reward: float
    answer_reward: float
    format_reward: float
    is_finished: bool


@dataclass(frozen=True)
class PreparedTrainingBatch:
    datums: list[Any]
    advantages: tuple[float, ...]
    total_completion_tokens: int
    informative_group_rate: float
    all_correct_group_rate: float
    all_wrong_group_rate: float


@dataclass(frozen=True)
class ClipKLLossMeta:
    sampling_logprobs: tuple[float, ...]
    reference_logprobs: tuple[float, ...]
    advantage: float
    completion_tokens: int


@dataclass(frozen=True)
class PreparedClipKLBatch:
    datums: list[Any]
    loss_metas: tuple[ClipKLLossMeta, ...]
    advantages: tuple[float, ...]
    total_completion_tokens: int
    informative_group_rate: float
    all_correct_group_rate: float
    all_wrong_group_rate: float


@dataclass(frozen=True)
class PyTrioRunState:
    step: int
    run_id: str
    cloud_checkpoint_uri: str
    sampler_state: dict[str, int]
    config: dict[str, Any]
    format_version: int = PYTRIO_STATE_VERSION


class ResumableQuestionSampler:
    """Deterministic shuffled question stream represented by epoch and cursor."""

    def __init__(self, num_items: int, seed: int):
        if num_items <= 0:
            raise ValueError("The training dataset must contain at least one question.")
        self.num_items = int(num_items)
        self.seed = int(seed)
        self.epoch = 0
        self.cursor = 0

    def _order(self) -> list[int]:
        seed_sequence = np.random.SeedSequence([self.seed, self.epoch])
        generator = np.random.default_rng(seed_sequence)
        return generator.permutation(self.num_items).tolist()

    def next_indices(self, count: int) -> list[int]:
        if count <= 0:
            raise ValueError("Question batch size must be greater than zero.")
        output: list[int] = []
        while len(output) < count:
            order = self._order()
            available = min(count - len(output), self.num_items - self.cursor)
            output.extend(order[self.cursor : self.cursor + available])
            self.cursor += available
            if self.cursor == self.num_items:
                self.epoch += 1
                self.cursor = 0
        return output

    def state_dict(self) -> dict[str, int]:
        return {
            "num_items": self.num_items,
            "seed": self.seed,
            "epoch": self.epoch,
            "cursor": self.cursor,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        saved_num_items = int(state["num_items"])
        saved_seed = int(state["seed"])
        if saved_num_items != self.num_items:
            raise ValueError(
                "Dataset size differs from the PyTRIO run state: "
                f"state={saved_num_items}, current={self.num_items}."
            )
        if saved_seed != self.seed:
            raise ValueError(
                "Sampler seed differs from the PyTRIO run state: "
                f"state={saved_seed}, current={self.seed}."
            )
        epoch = int(state["epoch"])
        cursor = int(state["cursor"])
        if epoch < 0 or not 0 <= cursor < self.num_items:
            raise ValueError("Invalid epoch or cursor in PyTRIO run state.")
        self.epoch = epoch
        self.cursor = cursor


def load_countdown_examples(
    data_path: str | Path,
    *,
    split: str,
    test_size: int,
) -> list[CountdownExample]:
    import pandas as pd

    if split not in {"train", "test"}:
        raise ValueError("split must be either 'train' or 'test'.")
    frame = pd.read_parquet(Path(data_path) / "data")
    if not 0 < test_size < len(frame):
        raise ValueError("test_size must be between zero and the dataset size.")
    selected = frame.iloc[:-test_size] if split == "train" else frame.iloc[-test_size:]
    examples = []
    for position, (_, row) in enumerate(selected.iterrows()):
        numbers = tuple(int(value) for value in row["nums"])
        examples.append(
            CountdownExample(
                index=position,
                numbers=numbers,
                target=int(row["target"]),
            )
        )
    return examples


def render_countdown_prompt(tokenizer: Any, example: CountdownExample) -> str:
    from grpo_core.data.countdown import RESPONSE_PROMPT, SYSTEM_MESSAGE, USER_TEMPLATE

    messages = [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {
            "role": "user",
            "content": USER_TEMPLATE.format(
                numbers=list(example.numbers), target=example.target
            ),
        },
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    if not isinstance(prompt, str):
        raise TypeError("The PyTRIO tokenizer chat template must return text.")
    return prompt + RESPONSE_PROMPT


def encode_countdown_prompt(
    tokenizer: Any,
    example: CountdownExample,
    *,
    max_prompt_len: int,
) -> tuple[str, tuple[int, ...]]:
    prompt = render_countdown_prompt(tokenizer, example)
    token_ids = tuple(
        int(value) for value in tokenizer.encode(prompt, add_special_tokens=False)
    )
    if len(token_ids) > max_prompt_len:
        raise ValueError(
            f"Prompt {example.index} contains {len(token_ids)} tokens, exceeding "
            f"max_prompt_len={max_prompt_len}."
        )
    return prompt, token_ids


def coerce_completion_logprobs(
    values: Sequence[float | None],
    *,
    expected_length: int,
) -> tuple[float, ...]:
    if len(values) != expected_length:
        raise ValueError(
            "PyTRIO returned a different number of completion tokens and logprobs: "
            f"tokens={expected_length}, logprobs={len(values)}."
        )
    return tuple(0.0 if value is None else float(value) for value in values)


def _group_advantages(
    rollouts: Sequence[RemoteRollout],
) -> tuple[tuple[float, ...], dict[str, float]]:
    groups: dict[int, list[int]] = defaultdict(list)
    for index, rollout in enumerate(rollouts):
        groups[rollout.group_id].append(index)

    advantages = [0.0] * len(rollouts)
    informative = 0
    all_correct = 0
    all_wrong = 0
    for indices in groups.values():
        rewards = np.asarray(
            [rollouts[index].raw_reward for index in indices], dtype=np.float64
        )
        mean = float(rewards.mean())
        std = float(rewards.std())
        if std > 0.0:
            informative += 1
        answers = [rollouts[index].answer_reward for index in indices]
        if all(value == 1.0 for value in answers):
            all_correct += 1
        if all(value == 0.0 for value in answers):
            all_wrong += 1
        for index, reward in zip(indices, rewards):
            advantages[index] = (float(reward) - mean) / (std + 1e-4)

    denominator = max(len(groups), 1)
    return tuple(advantages), {
        "informative_group_rate": informative / denominator,
        "all_correct_group_rate": all_correct / denominator,
        "all_wrong_group_rate": all_wrong / denominator,
    }


def prepare_zero_grpo_batch(
    trio_module: Any,
    rollouts: Sequence[RemoteRollout],
) -> PreparedTrainingBatch:
    if not rollouts:
        raise ValueError("Cannot prepare a PyTRIO update without rollouts.")
    total_completion_tokens = sum(
        len(rollout.completion_tokens) for rollout in rollouts
    )
    if total_completion_tokens == 0:
        raise ValueError("All PyTRIO rollouts have empty completions.")

    advantages, group_metrics = _group_advantages(rollouts)
    datums = []
    for rollout, advantage in zip(rollouts, advantages):
        if not rollout.completion_tokens or abs(advantage) <= 1e-12:
            continue
        tokens = list(rollout.prompt_tokens + rollout.completion_tokens)
        prompt_length = len(rollout.prompt_tokens)
        old_logprobs = ([0.0] * prompt_length + list(rollout.completion_logprobs))[1:]
        # PyTRIO's built-in importance-sampling loss uses a sum reduction. Scaling
        # here preserves the original local Zero-GRPO mean-over-response-tokens loss.
        scaled_advantage = advantage / total_completion_tokens
        token_advantages = (
            [0.0] * prompt_length + [scaled_advantage] * len(rollout.completion_tokens)
        )[1:]
        datums.append(
            trio_module.Datum(
                model_input=trio_module.ModelInput.from_ints(tokens=tokens[:-1]),
                loss_fn_inputs={
                    "target_tokens": np.asarray(tokens[1:], dtype=np.int32),
                    "logprobs": np.asarray(old_logprobs, dtype=np.float32),
                    "advantages": np.asarray(token_advantages, dtype=np.float32),
                },
            )
        )

    return PreparedTrainingBatch(
        datums=datums,
        advantages=advantages,
        total_completion_tokens=total_completion_tokens,
        informative_group_rate=group_metrics["informative_group_rate"],
        all_correct_group_rate=group_metrics["all_correct_group_rate"],
        all_wrong_group_rate=group_metrics["all_wrong_group_rate"],
    )


def prepare_clip_kl_batch(
    trio_module: Any,
    rollouts: Sequence[RemoteRollout],
    reference_logprobs: Sequence[Sequence[float]],
) -> PreparedClipKLBatch:
    """Prepare group advantages and reference scores for clipped GRPO + KL."""
    if not rollouts:
        raise ValueError("Cannot prepare a PyTRIO update without rollouts.")
    if len(rollouts) != len(reference_logprobs):
        raise ValueError("Each rollout must have one reference-logprob sequence.")

    total_completion_tokens = sum(
        len(rollout.completion_tokens) for rollout in rollouts
    )
    if total_completion_tokens == 0:
        raise ValueError("All PyTRIO rollouts have empty completions.")

    advantages, group_metrics = _group_advantages(rollouts)
    datums = []
    metas = []
    for rollout, advantage, reference in zip(
        rollouts, advantages, reference_logprobs, strict=True
    ):
        completion_tokens = len(rollout.completion_tokens)
        if not completion_tokens:
            continue
        reference_values = tuple(float(value) for value in reference)
        if len(reference_values) != completion_tokens:
            raise ValueError(
                "Reference logprobs must align with the rollout completion tokens."
            )
        if len(rollout.completion_logprobs) != completion_tokens:
            raise ValueError(
                "Sampling logprobs must align with the rollout completion tokens."
            )

        tokens = list(rollout.prompt_tokens + rollout.completion_tokens)
        datums.append(
            trio_module.Datum(
                model_input=trio_module.ModelInput.from_ints(tokens=tokens[:-1]),
                loss_fn_inputs={
                    "target_tokens": np.asarray(tokens[1:], dtype=np.int32),
                },
            )
        )
        metas.append(
            ClipKLLossMeta(
                sampling_logprobs=rollout.completion_logprobs,
                reference_logprobs=reference_values,
                advantage=float(advantage),
                completion_tokens=completion_tokens,
            )
        )

    return PreparedClipKLBatch(
        datums=datums,
        loss_metas=tuple(metas),
        advantages=advantages,
        total_completion_tokens=total_completion_tokens,
        informative_group_rate=group_metrics["informative_group_rate"],
        all_correct_group_rate=group_metrics["all_correct_group_rate"],
        all_wrong_group_rate=group_metrics["all_wrong_group_rate"],
    )


def make_clip_kl_loss_fn(
    metas: Sequence[ClipKLLossMeta],
    *,
    clip_epsilon: float,
    kl_beta: float,
    metric_recorder: dict[str, float] | None = None,
) -> Callable[
    [list[Any], list[torch.Tensor]],
    tuple[torch.Tensor, dict[str, float]],
]:
    """Build the token-level clipped GRPO objective with a reference KL penalty."""
    if not metas:
        raise ValueError("At least one loss metadata entry is required.")
    if not 0.0 < clip_epsilon < 1.0:
        raise ValueError("clip_epsilon must be in (0, 1).")
    if kl_beta < 0.0:
        raise ValueError("kl_beta must be non-negative.")
    batch_metas = tuple(metas)

    def loss_fn(
        data: list[Any], logprobs: list[torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if not (len(data) == len(logprobs) == len(batch_metas)):
            raise ValueError("Data, logprobs, and loss metadata must align.")

        sequence_losses = []
        policy_losses = []
        sequence_kls = []
        clipped_masks = []
        for current, meta in zip(logprobs, batch_metas, strict=True):
            if current.numel() < meta.completion_tokens:
                raise ValueError(
                    "Current-policy logprobs are shorter than the completion."
                )
            current_completion = current[-meta.completion_tokens :].float()
            sampling = torch.as_tensor(
                meta.sampling_logprobs,
                dtype=current_completion.dtype,
                device=current_completion.device,
            )
            reference = torch.as_tensor(
                meta.reference_logprobs,
                dtype=current_completion.dtype,
                device=current_completion.device,
            )
            advantage = torch.as_tensor(
                meta.advantage,
                dtype=current_completion.dtype,
                device=current_completion.device,
            )
            if not (
                current_completion.numel()
                == sampling.numel()
                == reference.numel()
            ):
                raise ValueError("Policy and reference token logprobs must align.")

            ratio = torch.exp(current_completion - sampling)
            clipped_ratio = ratio.clamp(
                1.0 - clip_epsilon, 1.0 + clip_epsilon
            )
            surrogate = torch.minimum(
                ratio * advantage, clipped_ratio * advantage
            )
            policy_loss = -surrogate.mean()

            reference_minus_policy = reference - current_completion
            token_kl = (
                torch.exp(reference_minus_policy)
                - reference_minus_policy
                - 1.0
            )
            sequence_kl = token_kl.mean()
            policy_losses.append(policy_loss)
            sequence_kls.append(sequence_kl)
            sequence_losses.append(policy_loss + kl_beta * sequence_kl)
            clipped_masks.append((ratio - 1.0).abs() > clip_epsilon)

        loss = torch.stack(sequence_losses).mean()
        policy_loss = torch.stack(policy_losses).mean()
        kl = torch.stack(sequence_kls).mean()
        clip_fraction = torch.cat(clipped_masks).float().mean()
        metrics = {
            "loss": float(loss.detach().item()),
            "policy_loss": float(policy_loss.detach().item()),
            "kl": float(kl.detach().item()),
            "clip_fraction": float(clip_fraction.detach().item()),
        }
        if metric_recorder is not None:
            metric_recorder.clear()
            metric_recorder.update(metrics)
        return loss, metrics

    return loss_fn


def save_run_state(path: str | Path, state: PyTrioRunState) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(asdict(state), file, ensure_ascii=False, indent=2)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    temporary_path.replace(output_path)


def load_run_state(path: str | Path) -> PyTrioRunState:
    with Path(path).open("r", encoding="utf-8") as file:
        payload = json.load(file)
    version = int(payload.get("format_version", 0))
    if version != PYTRIO_STATE_VERSION:
        raise ValueError(
            f"Unsupported PyTRIO run-state version {version}; "
            f"expected {PYTRIO_STATE_VERSION}."
        )
    return PyTrioRunState(
        step=int(payload["step"]),
        run_id=str(payload["run_id"]),
        cloud_checkpoint_uri=str(payload["cloud_checkpoint_uri"]),
        sampler_state={
            key: int(value) for key, value in payload["sampler_state"].items()
        },
        config=dict(payload["config"]),
        format_version=version,
    )


def validate_resume_config(
    saved: Mapping[str, Any], current: Mapping[str, Any]
) -> None:
    fields = (
        ("pytrio", "base_model"),
        ("pytrio", "rank"),
        ("pytrio", "train_mlp"),
        ("pytrio", "train_attn"),
        ("pytrio", "train_unembed"),
        ("data", "path"),
        ("data", "test_size"),
        ("training", "random_seed"),
        ("training", "loss_type"),
        ("training", "max_prompt_len"),
        ("training", "max_gen_len"),
        ("training", "num_questions_per_batch"),
        ("training", "num_answers_per_question"),
        ("training", "temperature"),
        ("training", "top_k"),
        ("training", "top_p"),
        ("training", "skip_unfinished_episodes"),
        ("grpo", "clip_epsilon"),
        ("grpo", "kl_beta"),
        ("grpo", "policy_epochs"),
        ("grpo", "reference_mode"),
        ("optimizer", "beta1"),
        ("optimizer", "beta2"),
        ("optimizer", "learning_rate"),
        ("optimizer", "eps"),
        ("optimizer", "weight_decay"),
        ("optimizer", "grad_clip_norm"),
    )
    differences = []
    for section, key in fields:
        saved_value = saved.get(section, {}).get(key)
        current_value = current.get(section, {}).get(key)
        if saved_value != current_value:
            differences.append(
                f"{section}.{key}: state={saved_value!r}, current={current_value!r}"
            )
    if differences:
        raise ValueError(
            "Configuration differs from the resumed PyTRIO run:\n  - "
            + "\n  - ".join(differences)
        )
