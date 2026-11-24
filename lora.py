from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, Iterator, Mapping, Sequence

import torch
from torch import nn


@dataclass(frozen=True)
class LoRAConfig:
    rank: int = 32
    alpha: float = 64.0
    dropout: float = 0.0
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )

    def validate(self) -> None:
        if self.rank <= 0:
            raise ValueError("LoRA rank must be greater than zero.")
        if self.alpha <= 0:
            raise ValueError("LoRA alpha must be greater than zero.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("LoRA dropout must be in [0, 1).")
        if not self.target_modules:
            raise ValueError("At least one LoRA target module is required.")

    def to_dict(self) -> Dict[str, object]:
        output = asdict(self)
        output["target_modules"] = list(self.target_modules)
        return output

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "LoRAConfig":
        targets = value.get("target_modules", cls.target_modules)
        if isinstance(targets, str):
            targets = tuple(item.strip() for item in targets.split(",") if item.strip())
        else:
            targets = tuple(str(item) for item in targets)
        config = cls(
            rank=int(value.get("rank", cls.rank)),
            alpha=float(value.get("alpha", cls.alpha)),
            dropout=float(value.get("dropout", cls.dropout)),
            target_modules=targets,
        )
        config.validate()
        return config


class LoRALinear(nn.Module):
    """A linear layer with a trainable low-rank residual branch."""

    def __init__(
        self,
        base_layer: nn.Linear,
        *,
        rank: int,
        alpha: float,
        dropout: float,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()
        self.adapter_enabled = True

        device = base_layer.weight.device
        dtype = base_layer.weight.dtype
        self.lora_A = nn.Parameter(
            torch.empty(self.rank, base_layer.in_features, device=device, dtype=dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base_layer.out_features, self.rank, device=device, dtype=dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        for parameter in self.base_layer.parameters():
            parameter.requires_grad_(False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = self.base_layer(inputs)
        if not self.adapter_enabled:
            return output
        adapter_inputs = self.dropout(inputs)
        adapter_output = torch.nn.functional.linear(adapter_inputs, self.lora_A)
        adapter_output = torch.nn.functional.linear(adapter_output, self.lora_B)
        return output + adapter_output * self.scaling


def _replace_target_modules(
    module: nn.Module,
    config: LoRAConfig,
    *,
    prefix: str = "",
) -> list[str]:
    replaced = []
    for child_name, child in list(module.named_children()):
        qualified_name = f"{prefix}.{child_name}" if prefix else child_name
        if child_name in config.target_modules and isinstance(child, nn.Linear):
            setattr(
                module,
                child_name,
                LoRALinear(
                    child,
                    rank=config.rank,
                    alpha=config.alpha,
                    dropout=config.dropout,
                ),
            )
            replaced.append(qualified_name)
        else:
            replaced.extend(
                _replace_target_modules(child, config, prefix=qualified_name)
            )
    return replaced


def inject_lora(model: nn.Module, config: LoRAConfig) -> list[str]:
    """Freeze a model and inject LoRA into every requested linear projection."""

    config.validate()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    replaced = _replace_target_modules(model, config)
    if not replaced:
        raise ValueError(
            "No LoRA modules were injected. Check lora.target_modules against the model."
        )
    return replaced


def iter_lora_modules(model: nn.Module) -> Iterator[LoRALinear]:
    for module in model.modules():
        if isinstance(module, LoRALinear):
            yield module


def trainable_lora_parameters(model: nn.Module) -> Iterable[nn.Parameter]:
    return (parameter for parameter in model.parameters() if parameter.requires_grad)


def lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {
        key: value
        for key, value in model.state_dict().items()
        if key.endswith(".lora_A") or key.endswith(".lora_B")
    }


def load_lora_state_dict(
    model: nn.Module, state_dict: Mapping[str, torch.Tensor]
) -> None:
    expected = set(lora_state_dict(model))
    actual = set(state_dict)
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing or unexpected:
        details = []
        if missing:
            details.append("missing=" + ", ".join(missing))
        if unexpected:
            details.append("unexpected=" + ", ".join(unexpected))
        raise ValueError("LoRA adapter state does not match the model: " + "; ".join(details))
    model.load_state_dict(dict(state_dict), strict=False)


@contextmanager
def adapters_disabled(model: nn.Module):
    modules = list(iter_lora_modules(model))
    previous = [module.adapter_enabled for module in modules]
    try:
        for module in modules:
            module.adapter_enabled = False
        yield
    finally:
        for module, enabled in zip(modules, previous):
            module.adapter_enabled = enabled


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return trainable, total

