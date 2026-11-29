from __future__ import annotations

import argparse
import copy
import gc
import html
import random
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from grpo_core.training.checkpointing import (
    ResumableRandomSampler,
    capture_rng_state,
    inspect_training_checkpoint,
    load_model_weights_only,
    load_training_checkpoint,
    restore_rng_state,
    save_training_checkpoint,
    validate_resume_config,
)
from grpo_core.training.grpo import rollout, update_policy
from grpo_core.training.lora import (
    LoRAConfig,
    adapters_disabled,
    count_parameters,
    inject_lora,
    trainable_lora_parameters,
)
from grpo_core.training.objectives import LOSS_TYPES, PolicyObjectiveConfig
from grpo_core.training.optimizer import MemoryEfficientAdamW


TUNING_METHODS = ("full", "lora")
NEW_CONFIG_SECTIONS = ("grpo", "eg_grpo", "lora")


def _copy_missing_resume_settings(
    config: Dict[str, Any], saved_config: Dict[str, Any]
) -> None:
    """Fill new settings from a checkpoint when an older config omits them."""

    training = config.setdefault("training", {})
    saved_training = saved_config.get("training", {})
    for key in ("loss_type", "tuning_method"):
        if key not in training and key in saved_training:
            training[key] = copy.deepcopy(saved_training[key])
    for section in NEW_CONFIG_SECTIONS:
        if section not in config and section in saved_config:
            config[section] = copy.deepcopy(saved_config[section])


def _apply_config_defaults(config: Dict[str, Any]) -> None:
    training = config.setdefault("training", {})
    training.setdefault("loss_type", "grpo_zero")
    training.setdefault("tuning_method", "full")

    grpo = config.setdefault("grpo", {})
    grpo.setdefault("clip_epsilon", 0.2)
    grpo.setdefault("kl_beta", 0.01)
    grpo.setdefault("policy_epochs", 2)
    grpo.setdefault("reference_mode", "auto")

    eg_grpo = config.setdefault("eg_grpo", {})
    eg_grpo.setdefault("low_fraction", 0.2)
    eg_grpo.setdefault("high_fraction", 0.5)
    eg_grpo.setdefault("kappa", 1.0)

    lora = config.setdefault("lora", {})
    lora.setdefault("rank", 32)
    lora.setdefault("alpha", 64.0)
    lora.setdefault("dropout", 0.0)
    lora.setdefault(
        "target_modules",
        [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )


def _apply_cli_overrides(
    config: Dict[str, Any],
    args: argparse.Namespace,
    *,
    default_tuning_method: Optional[str],
) -> None:
    training = config["training"]
    grpo = config["grpo"]
    eg_grpo = config["eg_grpo"]
    lora = config["lora"]

    if args.loss_type is not None:
        training["loss_type"] = args.loss_type
    if args.tuning_method is not None:
        training["tuning_method"] = args.tuning_method
    elif default_tuning_method is not None:
        training["tuning_method"] = default_tuning_method
    if args.clip_epsilon is not None:
        grpo["clip_epsilon"] = args.clip_epsilon
    if args.kl_beta is not None:
        grpo["kl_beta"] = args.kl_beta
    if args.policy_epochs is not None:
        grpo["policy_epochs"] = args.policy_epochs
    if args.reference_mode is not None:
        grpo["reference_mode"] = args.reference_mode
    if args.eg_low_fraction is not None:
        eg_grpo["low_fraction"] = args.eg_low_fraction
    if args.eg_high_fraction is not None:
        eg_grpo["high_fraction"] = args.eg_high_fraction
    if args.eg_kappa is not None:
        eg_grpo["kappa"] = args.eg_kappa
    if args.lora_rank is not None:
        lora["rank"] = args.lora_rank
    if args.lora_alpha is not None:
        lora["alpha"] = args.lora_alpha
    if args.lora_dropout is not None:
        lora["dropout"] = args.lora_dropout
    if args.lora_target_modules is not None:
        lora["target_modules"] = [
            item.strip()
            for item in args.lora_target_modules.split(",")
            if item.strip()
        ]


def _resolve_reference_mode(config: Dict[str, Any]) -> str:
    tuning_method = config["training"]["tuning_method"]
    reference_mode = config["grpo"]["reference_mode"]
    if reference_mode == "auto":
        reference_mode = "lora_base" if tuning_method == "lora" else "old_policy"
    if reference_mode == "lora_base" and tuning_method != "lora":
        raise ValueError("reference_mode=lora_base requires tuning_method=lora.")
    if reference_mode not in {"old_policy", "lora_base"}:
        raise ValueError(f"Unsupported reference mode: {reference_mode!r}.")
    config["grpo"]["reference_mode"] = reference_mode
    return reference_mode


def _validate_config(config: Dict[str, Any]) -> None:
    training = config["training"]
    if training["loss_type"] not in LOSS_TYPES:
        raise ValueError(f"Unknown loss type: {training['loss_type']!r}.")
    if training["tuning_method"] not in TUNING_METHODS:
        raise ValueError(f"Unknown tuning method: {training['tuning_method']!r}.")
    batch_size = int(training["batch_size"])
    questions = int(training["num_questions_per_batch"])
    if questions <= 0 or batch_size % questions:
        raise ValueError(
            "training.batch_size must be divisible by "
            "training.num_questions_per_batch."
        )
    PolicyObjectiveConfig(
        loss_type=training["loss_type"],
        clip_epsilon=float(config["grpo"]["clip_epsilon"]),
        kl_beta=float(config["grpo"]["kl_beta"]),
        policy_epochs=int(config["grpo"]["policy_epochs"]),
        reference_mode=config["grpo"]["reference_mode"],
        eg_low_fraction=float(config["eg_grpo"]["low_fraction"]),
        eg_high_fraction=float(config["eg_grpo"]["high_fraction"]),
        eg_kappa=float(config["eg_grpo"]["kappa"]),
    ).validate()
    LoRAConfig.from_mapping(config["lora"])


def _objective_config(config: Dict[str, Any]) -> PolicyObjectiveConfig:
    return PolicyObjectiveConfig(
        loss_type=config["training"]["loss_type"],
        clip_epsilon=float(config["grpo"]["clip_epsilon"]),
        kl_beta=float(config["grpo"]["kl_beta"]),
        policy_epochs=int(config["grpo"]["policy_epochs"]),
        reference_mode=config["grpo"]["reference_mode"],
        eg_low_fraction=float(config["eg_grpo"]["low_fraction"]),
        eg_high_fraction=float(config["eg_grpo"]["high_fraction"]),
        eg_kappa=float(config["eg_grpo"]["kappa"]),
    )


def _run_slug(config: Dict[str, Any]) -> str:
    loss_type = config["training"]["loss_type"]
    if config["training"]["tuning_method"] == "lora":
        tuning = f"lora-r{int(config['lora']['rank'])}"
    else:
        tuning = "full"
    return f"{loss_type}__{tuning}"


def _checkpoint_filename(config: Dict[str, Any], step: int) -> str:
    return f"ckpt_{step:06d}__{_run_slug(config)}.pt"


def evaluate(model, tokenizer, device, dtype, config):
    from grpo_core.data.countdown import CountdownTasksDataset, reward_function

    test_dataset = CountdownTasksDataset(
        data_path=config["data"]["path"],
        tokenizer=tokenizer,
        split="test",
        test_size=config["data"]["test_size"],
    )
    dataloader = DataLoader(
        test_dataset,
        shuffle=False,
        collate_fn=CountdownTasksDataset.collate_fn,
        batch_size=config["training"]["batch_size"] // 2,
        drop_last=False,
    )
    success = []
    for batch in dataloader:
        episodes = rollout(
            model=model,
            tokenizer=tokenizer,
            batch=batch,
            max_gen_len=config["training"]["max_gen_len"] * 2,
            num_answer_per_question=1,
            reward_function=reward_function,
            device=device,
            dtype=dtype,
        )
        success.extend([episode.reward_info["answer_reward"] for episode in episodes])
    return np.mean(success)


def main(
    config_path: str,
    *,
    resume_path: Optional[str] = None,
    init_from_checkpoint: Optional[str] = None,
    additional_steps: Optional[int] = None,
    max_steps: Optional[int] = None,
    args: Optional[argparse.Namespace] = None,
    default_tuning_method: Optional[str] = None,
) -> None:
    from grpo_core.data.countdown import CountdownTasksDataset, reward_function
    from grpo_core.models.qwen2 import Transformer
    from grpo_core.models.tokenizer import Tokenizer
    from torch.utils.tensorboard.writer import SummaryWriter

    config_path_obj = Path(config_path).expanduser().resolve()
    with config_path_obj.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise TypeError("The training config must be a YAML mapping.")

    resolved_resume_path = (
        Path(resume_path).expanduser().resolve() if resume_path else None
    )
    resume_inspection = None
    if resolved_resume_path is not None:
        if not resolved_resume_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {resolved_resume_path}")
        resume_inspection = inspect_training_checkpoint(resolved_resume_path)
        _copy_missing_resume_settings(config, resume_inspection["config"])

    _apply_config_defaults(config)
    if args is not None:
        _apply_cli_overrides(
            config, args, default_tuning_method=default_tuning_method
        )
    elif default_tuning_method is not None:
        config["training"]["tuning_method"] = default_tuning_method
    _resolve_reference_mode(config)
    _validate_config(config)

    if additional_steps is not None and additional_steps <= 0:
        raise ValueError("--additional-steps must be greater than zero.")
    if max_steps is not None and max_steps <= 0:
        raise ValueError("--max-steps must be greater than zero.")
    if resume_path and init_from_checkpoint:
        raise ValueError("--resume and --init-from-checkpoint are mutually exclusive.")

    tuning_method = config["training"]["tuning_method"]
    loss_type = config["training"]["loss_type"]
    if resume_inspection is not None and not resume_inspection["legacy"]:
        checkpoint_tuning = resume_inspection["tuning_method"]
        if checkpoint_tuning != tuning_method:
            raise ValueError(
                "Checkpoint tuning method differs from selected configuration: "
                f"checkpoint={checkpoint_tuning!r}, current={tuning_method!r}."
            )
    if (
        resume_inspection is not None
        and resume_inspection["legacy"]
        and tuning_method == "lora"
    ):
        raise ValueError(
            "Legacy full-model checkpoints cannot be resumed as LoRA. Use "
            "--init-from-checkpoint to start a new LoRA run from those weights."
        )

    pretrained_model_path = Path(config["model"]["pretrained_model_path"])
    device = torch.device(config["model"]["device"])
    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }.get(config["model"]["dtype"], torch.bfloat16)
    random_seed = int(config["training"]["random_seed"])
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)

    batch_size = int(config["training"]["batch_size"])
    questions_per_batch = int(config["training"]["num_questions_per_batch"])
    answers_per_question = batch_size // questions_per_batch
    tokenizer = Tokenizer(str(pretrained_model_path / "tokenizer.json"))
    train_dataset = CountdownTasksDataset(
        data_path=config["data"]["path"],
        tokenizer=tokenizer,
        split="train",
        test_size=config["data"]["test_size"],
    )
    train_sampler = ResumableRandomSampler(train_dataset, seed=random_seed)
    dataloader_generator = torch.Generator(device="cpu")
    dataloader_generator.manual_seed(random_seed)
    train_dataloader = DataLoader(
        train_dataset,
        sampler=train_sampler,
        collate_fn=CountdownTasksDataset.collate_fn,
        generator=dataloader_generator,
        batch_size=questions_per_batch,
        num_workers=0,
    )

    model = Transformer.from_pretrained(pretrained_model_path, device=device)
    resolved_init_path = None
    if init_from_checkpoint is not None:
        resolved_init_path = Path(init_from_checkpoint).expanduser().resolve()
    elif resume_inspection is not None and tuning_method == "lora":
        saved_base = resume_inspection["training_metadata"].get(
            "base_initialization_checkpoint"
        )
        if saved_base:
            resolved_init_path = Path(saved_base).expanduser().resolve()
    if resolved_init_path is not None:
        if not resolved_init_path.is_file():
            raise FileNotFoundError(
                f"Base initialization checkpoint not found: {resolved_init_path}"
            )
        initialized_step = load_model_weights_only(resolved_init_path, model)
        print(
            f"Initialized model weights from {resolved_init_path} "
            f"(source step {initialized_step})."
        )

    replaced_modules = []
    if tuning_method == "lora":
        lora_config = LoRAConfig.from_mapping(config["lora"])
        replaced_modules = inject_lora(model, lora_config)
        trainable, total = count_parameters(model)
        print(
            f"Injected LoRA into {len(replaced_modules)} modules; "
            f"trainable parameters: {trainable:,}/{total:,} "
            f"({100.0 * trainable / total:.3f}%)."
        )
        optimizer_parameters = list(trainable_lora_parameters(model))
    else:
        optimizer_parameters = list(model.parameters())
    model.train()

    optimizer = MemoryEfficientAdamW(
        optimizer_parameters,
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
        betas=config["training"]["betas"],
        enabled=config["training"]["memory_efficient_adamw"],
    )

    resume_state = None
    if resolved_resume_path is not None:
        print(f"Loading training checkpoint from {resolved_resume_path}")
        resume_state = load_training_checkpoint(
            resolved_resume_path,
            model=model,
            optimizer=optimizer,
            sampler=train_sampler,
        )
        resume_kind = "exact resume" if resume_state.exact else "weights-only warm start"
        print(f"Restored step {resume_state.step} ({resume_kind}).")
        if resume_state.exact and resume_state.saved_config is not None:
            validate_resume_config(resume_state.saved_config, config)

    objective_config = _objective_config(config)
    reference_context = None
    if loss_type != "grpo_zero" and objective_config.reference_mode == "lora_base":
        reference_context = lambda: adapters_disabled(model)
    if (
        loss_type != "grpo_zero"
        and objective_config.reference_mode == "old_policy"
        and tuning_method == "full"
    ):
        warnings.warn(
            "Full-parameter training uses the rollout policy as the low-memory KL "
            "reference. This is a proximal KL, not a fixed base-model KL.",
            stacklevel=2,
        )

    restored_rng_state = (
        capture_rng_state()
        if resume_state is not None and resume_state.exact
        else None
    )
    start_step = resume_state.step if resume_state is not None else 0
    if max_steps is not None and max_steps <= start_step:
        raise ValueError(
            f"--max-steps ({max_steps}) must be greater than restored step "
            f"({start_step})."
        )
    stop_step = start_step + additional_steps if additional_steps is not None else max_steps

    run_id = (
        resume_state.run_metadata.get("run_id")
        if resume_state is not None and resume_state.exact
        else None
    ) or datetime.now().strftime(r"%Y%m%d-%H%M%S")
    run_slug = _run_slug(config)
    log_dir = (
        resume_state.run_metadata.get("log_dir")
        if resume_state is not None and resume_state.exact
        else None
    ) or str(Path(config["training"]["log_dir"]) / run_slug / run_id)
    checkpoint_dir = (
        Path(resume_state.run_metadata["checkpoint_dir"])
        if resume_state is not None
        and resume_state.exact
        and resume_state.run_metadata.get("checkpoint_dir")
        else Path(config["training"]["ckpt_dir"]) / run_slug / run_id
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    tb_writer = SummaryWriter(
        log_dir=log_dir,
        purge_step=start_step + 1 if resume_state is not None else None,
    )
    if restored_rng_state is not None:
        restore_rng_state(restored_rng_state)

    run_metadata = {
        "run_id": run_id,
        "run_slug": run_slug,
        "log_dir": str(log_dir),
        "checkpoint_dir": str(checkpoint_dir),
        "config_path": str(config_path_obj),
        "resumed_from": str(resolved_resume_path) if resolved_resume_path else None,
    }
    training_metadata = {
        "loss_type": loss_type,
        "tuning_method": tuning_method,
        "reference_mode": objective_config.reference_mode,
        "base_initialization_checkpoint": (
            str(resolved_init_path) if resolved_init_path else None
        ),
        "lora": copy.deepcopy(config["lora"]) if tuning_method == "lora" else None,
        "lora_modules": replaced_modules,
    }

    print(
        f"Training objective={loss_type}, tuning={tuning_method}, "
        f"reference={objective_config.reference_mode}"
    )
    print(f"Checkpoints will be written to {checkpoint_dir}")
    last_saved_step = None

    def save_checkpoint(step: int) -> Path:
        nonlocal last_saved_step
        tb_writer.flush()
        output_file = checkpoint_dir / _checkpoint_filename(config, step)
        save_training_checkpoint(
            output_file,
            model=model,
            optimizer=optimizer,
            sampler=train_sampler,
            step=step,
            config=config,
            run_metadata=run_metadata,
            training_metadata=training_metadata,
            tuning_method=tuning_method,
        )
        last_saved_step = step
        print(f"Saved {tuning_method} training checkpoint to {output_file}")
        return output_file

    last_step = start_step
    start_time = time.time()
    checkpoint_safe = True
    try:
        for batch in train_dataloader:
            step = last_step + 1
            episodes = rollout(
                model=model,
                tokenizer=tokenizer,
                batch=batch,
                max_gen_len=config["training"]["max_gen_len"],
                num_answer_per_question=answers_per_question,
                reward_function=reward_function,
                device=device,
                dtype=dtype,
            )
            if config["training"]["skip_unfinished_episodes"]:
                episodes = [episode for episode in episodes if episode.is_finished]
            checkpoint_safe = False
            results = update_policy(
                model=model,
                optimizer=optimizer,
                episodes=episodes,
                micro_batch_size=config["training"]["micro_batch_size"],
                pad_token_id=tokenizer.pad_token_id,
                max_grad_norm=config["training"]["max_grad_norm"],
                device=device,
                dtype=dtype,
                objective_config=objective_config,
                reference_context=reference_context,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            last_step = step
            checkpoint_safe = True
            end_time = time.time()
            duration = end_time - start_time
            start_time = end_time

            rewards = [episode.reward for episode in episodes]
            answer_rewards = [
                episode.reward_info["answer_reward"] for episode in episodes
            ]
            format_rewards = [
                episode.reward_info["format_reward"] for episode in episodes
            ]
            metrics = {
                "loss": results["loss"],
                "policy_loss": results["policy_loss"],
                "kl": results["kl"],
                "clip_fraction": results["clip_fraction"],
                "mean_reward": float(np.mean(rewards)),
                "std_reward": float(np.std(rewards)),
                "success_rate/train": float(np.mean(answer_rewards)),
                "format_reward": float(np.mean(format_rewards)),
                "grad_norm": results["grad_norm"],
                "duration": duration,
                "num_finished_episodes": sum(
                    episode.is_finished for episode in episodes
                ),
                "learning_rate": optimizer.param_groups[0]["lr"],
                "mean_response_len": float(
                    np.mean([len(episode.generated_token_ids) for episode in episodes])
                ),
                "entropy": results["entropy"],
                "groups/informative_rate": results["informative_group_rate"],
                "groups/all_correct_rate": results["all_correct_group_rate"],
                "groups/all_wrong_rate": results["all_wrong_group_rate"],
            }
            for key in (
                "entropy_p50",
                "entropy_p80",
                "entropy_p95",
                "entropy_max",
                "eg_entropy_bonus_scale",
                "eg_low_token_fraction",
                "eg_high_token_fraction",
            ):
                if key in results:
                    metrics[key.replace("_", "/", 1)] = results[key]

            print(
                f"\rStep {step}, objective: {loss_type}, "
                f"mean_reward: {metrics['mean_reward']:.2f}, "
                f"train success_rate: {metrics['success_rate/train']:.2f}, "
                f"grad_norm: {metrics['grad_norm']:.2f}, duration: {duration:.2f}, "
                f"KL: {metrics['kl']:.4f}, entropy: {metrics['entropy']:.4f}"
            )
            if step % config["training"]["eval_interval"] == 0:
                eval_success_rate = evaluate(model, tokenizer, device, dtype, config)
                print(f"\rEval success rate: {eval_success_rate:.2f}" + " " * 100)
                tb_writer.add_scalar("success_rate/eval", eval_success_rate, step)
            for name, value in metrics.items():
                tb_writer.add_scalar(name, value, step)
            for index, episode in enumerate(episodes):
                text = html.escape(episode.text)
                tb_writer.add_text(f"text_{index}", f"<pre>{text}</pre>", step)

            if step % config["training"]["ckpt_save_interval"] == 0:
                save_checkpoint(step)
            if stop_step is not None and step >= stop_step:
                break

        if last_step > start_step and last_saved_step != last_step:
            save_checkpoint(last_step)
        if stop_step is not None and last_step < stop_step:
            print(
                f"Training data was exhausted at step {last_step} before requested "
                f"stop step {stop_step}."
            )
    except torch.OutOfMemoryError:
        if device.type == "cuda":
            model.del_kv_cache()
            gc.collect()
            torch.cuda.empty_cache()
        if (
            checkpoint_safe
            and last_step > start_step
            and last_saved_step != last_step
        ):
            try:
                emergency_path = save_checkpoint(last_step)
                print(
                    "Saved the most recent complete step after CUDA OOM to "
                    f"{emergency_path}"
                )
            except Exception as save_error:
                warnings.warn(
                    f"Could not save an emergency checkpoint: {save_error}",
                    stacklevel=2,
                )
        raise
    finally:
        tb_writer.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train GRPO-Zero, clipped GRPO, or EG-GRPO."
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    checkpoint_group = parser.add_mutually_exclusive_group()
    checkpoint_group.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Exactly resume a matching full-state or LoRA checkpoint.",
    )
    checkpoint_group.add_argument(
        "--init-from-checkpoint",
        type=str,
        default=None,
        help="Start a new run using model weights from a full-model checkpoint.",
    )
    step_group = parser.add_mutually_exclusive_group()
    step_group.add_argument("--additional-steps", type=int, default=None)
    step_group.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--loss-type", choices=LOSS_TYPES, default=None)
    parser.add_argument("--tuning-method", choices=TUNING_METHODS, default=None)
    parser.add_argument("--clip-epsilon", type=float, default=None)
    parser.add_argument("--kl-beta", type=float, default=None)
    parser.add_argument("--policy-epochs", type=int, default=None)
    parser.add_argument(
        "--reference-mode",
        choices=("auto", "old_policy", "lora_base"),
        default=None,
    )
    parser.add_argument("--eg-low-fraction", type=float, default=None)
    parser.add_argument("--eg-high-fraction", type=float, default=None)
    parser.add_argument("--eg-kappa", type=float, default=None)
    parser.add_argument("--lora-rank", type=int, default=None)
    parser.add_argument("--lora-alpha", type=float, default=None)
    parser.add_argument("--lora-dropout", type=float, default=None)
    parser.add_argument(
        "--lora-target-modules",
        type=str,
        default=None,
        help="Comma-separated projection names.",
    )
    return parser


def run_cli(*, default_tuning_method: Optional[str] = None) -> None:
    parser = build_parser()
    args = parser.parse_args()
    main(
        args.config,
        resume_path=args.resume,
        init_from_checkpoint=args.init_from_checkpoint,
        additional_steps=args.additional_steps,
        max_steps=args.max_steps,
        args=args,
        default_tuning_method=default_tuning_method,
    )


if __name__ == "__main__":
    run_cli()
