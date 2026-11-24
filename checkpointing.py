from __future__ import annotations

import os
import random
import re
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Optional, Sized

import numpy as np
import torch
from torch.utils.data import Sampler


CHECKPOINT_FORMAT_VERSION = 1
CHECKPOINT_STEP_PATTERN = re.compile(r"ckpt_(\d+)")
EXACT_RESUME_CONFIG_KEYS = (
    ("model", "dtype"),
    ("data", "path"),
    ("data", "test_size"),
    ("training", "max_gen_len"),
    ("training", "batch_size"),
    ("training", "num_questions_per_batch"),
    ("training", "micro_batch_size"),
    ("training", "max_grad_norm"),
    ("training", "skip_unfinished_episodes"),
    ("training", "memory_efficient_adamw"),
)


class ResumableRandomSampler(Sampler[int]):
    """Random sampler whose permutation and cursor can be checkpointed."""

    def __init__(self, data_source: Sized, seed: int) -> None:
        self.num_samples = len(data_source)
        self.seed = int(seed)
        generator = torch.Generator(device="cpu")
        generator.manual_seed(self.seed)
        self.permutation = torch.randperm(
            self.num_samples, generator=generator, device="cpu"
        )
        self.position = 0

    def __iter__(self) -> Iterator[int]:
        while self.position < self.num_samples:
            index = int(self.permutation[self.position].item())
            self.position += 1
            yield index

    def __len__(self) -> int:
        return self.num_samples - self.position

    def state_dict(self) -> Dict[str, Any]:
        return {
            "num_samples": self.num_samples,
            "seed": self.seed,
            "position": self.position,
            "permutation": self.permutation.clone(),
        }

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        saved_num_samples = int(state_dict["num_samples"])
        if saved_num_samples != self.num_samples:
            raise ValueError(
                "Dataset size changed since the checkpoint was saved: "
                f"checkpoint={saved_num_samples}, current={self.num_samples}."
            )

        permutation = torch.as_tensor(
            state_dict["permutation"], dtype=torch.int64, device="cpu"
        ).reshape(-1)
        if permutation.numel() != self.num_samples:
            raise ValueError("Checkpoint sampler permutation has the wrong length.")
        expected = torch.arange(
            self.num_samples, dtype=torch.int64, device="cpu"
        )
        if not torch.equal(torch.sort(permutation).values, expected):
            raise ValueError("Checkpoint sampler permutation is invalid.")

        position = int(state_dict["position"])
        if position < 0 or position > self.num_samples:
            raise ValueError(f"Invalid sampler position: {position}.")

        self.seed = int(state_dict.get("seed", self.seed))
        self.permutation = permutation
        self.position = position


@dataclass(frozen=True)
class ResumeState:
    step: int
    exact: bool
    run_metadata: Dict[str, Any]
    saved_config: Optional[Dict[str, Any]]


def capture_rng_state() -> Dict[str, Any]:
    numpy_state = np.random.get_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    return {
        "python": random.getstate(),
        "numpy": {
            "bit_generator": numpy_state[0],
            "state": torch.from_numpy(numpy_state[1].copy()),
            "position": int(numpy_state[2]),
            "has_gauss": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": cuda_states,
    }


def restore_rng_state(state: Mapping[str, Any]) -> None:
    if "python" in state:
        random.setstate(state["python"])

    if "numpy" in state:
        numpy_state = state["numpy"]
        keys = torch.as_tensor(numpy_state["state"], device="cpu").numpy()
        np.random.set_state(
            (
                str(numpy_state["bit_generator"]),
                keys.astype(np.uint32, copy=False),
                int(numpy_state["position"]),
                int(numpy_state["has_gauss"]),
                float(numpy_state["cached_gaussian"]),
            )
        )

    if "torch_cpu" in state:
        torch.set_rng_state(torch.as_tensor(state["torch_cpu"], device="cpu"))

    saved_cuda_states = state.get("torch_cuda", [])
    if saved_cuda_states and torch.cuda.is_available():
        current_device_count = torch.cuda.device_count()
        if len(saved_cuda_states) != current_device_count:
            warnings.warn(
                "CUDA device count differs from the checkpoint; restoring RNG states "
                "only for devices available in both environments.",
                stacklevel=2,
            )
        for device_index, cuda_state in enumerate(
            saved_cuda_states[:current_device_count]
        ):
            torch.cuda.set_rng_state(cuda_state, device=device_index)


def infer_step_from_path(checkpoint_path: Path) -> int:
    match = CHECKPOINT_STEP_PATTERN.search(checkpoint_path.stem)
    return int(match.group(1)) if match else 0


def validate_resume_config(
    saved_config: Mapping[str, Any], current_config: Mapping[str, Any]
) -> None:
    """Reject changes that would alter the resumed optimization trajectory."""

    mismatches = []
    for section, key in EXACT_RESUME_CONFIG_KEYS:
        saved_value = saved_config.get(section, {}).get(key)
        current_value = current_config.get(section, {}).get(key)
        if saved_value != current_value:
            mismatches.append(
                f"{section}.{key}: checkpoint={saved_value!r}, current={current_value!r}"
            )
    if mismatches:
        raise ValueError(
            "Configuration differs from the exact-resume checkpoint:\n  - "
            + "\n  - ".join(mismatches)
        )


def _optimizer_metadata(optimizer: torch.optim.Optimizer) -> Dict[str, Any]:
    return {
        "class": f"{optimizer.__class__.__module__}.{optimizer.__class__.__qualname__}",
        "memory_efficient": bool(getattr(optimizer, "enabled", False)),
        "pin_memory": bool(getattr(optimizer, "pin_memory", False)),
    }


def save_training_checkpoint(
    output_path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    sampler: ResumableRandomSampler,
    step: int,
    config: Mapping[str, Any],
    run_metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Atomically save all state required to resume the next training step."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.name + ".tmp")
    checkpoint = {
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "pytorch_version": str(torch.__version__),
        "step": int(step),
        "next_step": int(step) + 1,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "optimizer_metadata": _optimizer_metadata(optimizer),
        "sampler_state_dict": sampler.state_dict(),
        "rng_state": capture_rng_state(),
        "config": dict(config),
        "run_metadata": dict(run_metadata or {}),
    }
    torch.save(checkpoint, temporary_path)
    os.replace(temporary_path, output_path)
    return output_path


def load_training_checkpoint(
    checkpoint_path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    sampler: ResumableRandomSampler,
) -> ResumeState:
    """Load a full checkpoint, or fall back to weights-only legacy loading."""

    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must contain a dictionary.")

    if "model_state_dict" not in checkpoint:
        model.load_state_dict(checkpoint, strict=True)
        step = infer_step_from_path(checkpoint_path)
        warnings.warn(
            "Loaded a legacy weights-only checkpoint. Optimizer moments, data order, "
            "and RNG state were not stored, so this is a warm start rather than an "
            "exact resume.",
            stacklevel=2,
        )
        return ResumeState(
            step=step,
            exact=False,
            run_metadata={},
            saved_config=None,
        )

    format_version = int(checkpoint.get("checkpoint_format_version", 0))
    if format_version > CHECKPOINT_FORMAT_VERSION:
        raise ValueError(
            f"Checkpoint format {format_version} is newer than supported format "
            f"{CHECKPOINT_FORMAT_VERSION}."
        )

    model.load_state_dict(checkpoint["model_state_dict"], strict=True)

    saved_optimizer_metadata = checkpoint.get("optimizer_metadata", {})
    current_optimizer_metadata = _optimizer_metadata(optimizer)
    saved_optimizer_class = saved_optimizer_metadata.get("class")
    if (
        saved_optimizer_class is not None
        and saved_optimizer_class != current_optimizer_metadata["class"]
    ):
        raise ValueError(
            "Optimizer class differs from the saved checkpoint: "
            f"checkpoint={saved_optimizer_class}, "
            f"current={current_optimizer_metadata['class']}."
        )
    saved_memory_efficient = saved_optimizer_metadata.get("memory_efficient")
    if (
        saved_memory_efficient is not None
        and bool(saved_memory_efficient)
        != current_optimizer_metadata["memory_efficient"]
    ):
        raise ValueError(
            "memory_efficient_adamw differs from the saved checkpoint. Use the "
            "same optimizer mode for an exact resume."
        )

    required_keys = (
        "optimizer_state_dict",
        "sampler_state_dict",
        "rng_state",
    )
    missing_keys = [key for key in required_keys if key not in checkpoint]
    if missing_keys:
        warnings.warn(
            "Checkpoint is missing exact-resume state: " + ", ".join(missing_keys),
            stacklevel=2,
        )
    if "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if "sampler_state_dict" in checkpoint:
        sampler.load_state_dict(checkpoint["sampler_state_dict"])
    if "rng_state" in checkpoint:
        restore_rng_state(checkpoint["rng_state"])

    step = int(checkpoint.get("step", infer_step_from_path(checkpoint_path)))
    run_metadata = dict(checkpoint.get("run_metadata", {}))
    saved_config = checkpoint.get("config")
    del checkpoint
    return ResumeState(
        step=step,
        exact=not missing_keys,
        run_metadata=run_metadata,
        saved_config=dict(saved_config) if saved_config is not None else None,
    )
