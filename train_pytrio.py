from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from countdown_task import reward_function
from pytrio_backend import (
    CountdownExample,
    PyTrioRunState,
    RemoteRollout,
    ResumableQuestionSampler,
    coerce_completion_logprobs,
    encode_countdown_prompt,
    load_countdown_examples,
    load_run_state,
    prepare_zero_grpo_batch,
    save_run_state,
    validate_resume_config,
)


def _import_pytrio():
    try:
        import pytrio as trio
    except ImportError as error:
        raise RuntimeError(
            "PyTRIO is not installed. Run with: "
            "uv run --extra pytrio --no-dev --frozen python train_pytrio.py ..."
        ) from error
    return trio


def _load_environment(
    config_path: str | Path, env_file: str | Path | None = None
) -> Path | None:
    try:
        from dotenv import load_dotenv
    except ImportError as error:
        raise RuntimeError(
            "python-dotenv is not installed. Run this entry point with the "
            "PyTRIO extra: uv run --extra pytrio ..."
        ) from error

    selected_path = (
        Path(env_file).expanduser()
        if env_file is not None
        else Path(config_path).expanduser().resolve().parent / ".env"
    )
    if not selected_path.is_file():
        if env_file is not None:
            raise FileNotFoundError(f"Environment file not found: {selected_path}")
        return None
    resolved_path = selected_path.resolve()
    # Explicit shell/CI variables take precedence over values in .env.
    load_dotenv(dotenv_path=resolved_path, override=False)
    return resolved_path


def _load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).expanduser().open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise TypeError("The PyTRIO config must be a YAML mapping.")
    for section in ("pytrio", "data", "training", "optimizer"):
        if not isinstance(config.get(section), dict):
            raise TypeError(f"Missing mapping section {section!r} in PyTRIO config.")
    _validate_config(config)
    return config


def _validate_config(config: Mapping[str, Any]) -> None:
    service = config["pytrio"]
    training = config["training"]
    optimizer = config["optimizer"]
    rank = int(service["rank"])
    if not 4 <= rank <= 64:
        raise ValueError("PyTRIO LoRA rank must be between 4 and 64.")
    for key in (
        "max_prompt_len",
        "max_gen_len",
        "num_questions_per_batch",
        "num_answers_per_question",
        "max_steps",
    ):
        if int(training[key]) <= 0:
            raise ValueError(f"training.{key} must be greater than zero.")
    if int(training["num_answers_per_question"]) < 2:
        raise ValueError(
            "training.num_answers_per_question must be at least two for GRPO."
        )
    if int(training["checkpoint_interval"]) <= 0:
        raise ValueError("training.checkpoint_interval must be greater than zero.")
    if int(training["eval_interval"]) < 0:
        raise ValueError("training.eval_interval cannot be negative.")
    if int(training["eval_questions"]) < 0:
        raise ValueError("training.eval_questions cannot be negative.")
    if int(training["eval_interval"]) and int(training["eval_questions"]) == 0:
        raise ValueError(
            "training.eval_questions must be positive when evaluation is enabled."
        )
    if int(training["random_seed"]) < 0:
        raise ValueError("training.random_seed cannot be negative.")
    if float(training["temperature"]) < 0.0:
        raise ValueError("training.temperature cannot be negative.")
    if not 0.0 < float(training["top_p"]) <= 1.0:
        raise ValueError("training.top_p must be in (0, 1].")
    if int(training["top_k"]) == 0 or int(training["top_k"]) < -1:
        raise ValueError("training.top_k must be -1 or a positive integer.")
    if float(optimizer["learning_rate"]) <= 0.0:
        raise ValueError("optimizer.learning_rate must be greater than zero.")
    for key in ("beta1", "beta2"):
        if not 0.0 <= float(optimizer[key]) < 1.0:
            raise ValueError(f"optimizer.{key} must be in [0, 1).")


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _to_float_array(values: Any) -> np.ndarray:
    if hasattr(values, "tolist"):
        values = values.tolist()
    return np.asarray(
        [0.0 if value is None else float(value) for value in values],
        dtype=np.float64,
    )


def _importance_sampling_loss(result: Any, datums: Sequence[Any]) -> float:
    outputs = _field(result, "loss_fn_outputs", [])
    if not outputs:
        metrics = _field(result, "metrics", {})
        return float(_field(metrics, "loss_sum", 0.0))
    current = np.concatenate(
        [_to_float_array(_field(output, "logprobs", [])) for output in outputs]
    )
    old = np.concatenate(
        [_to_float_array(datum.loss_fn_inputs["logprobs"]) for datum in datums]
    )
    advantages = np.concatenate(
        [_to_float_array(datum.loss_fn_inputs["advantages"]) for datum in datums]
    )
    mask = advantages != 0.0
    if not bool(mask.any()):
        return 0.0
    return float(-np.sum(np.exp(current[mask] - old[mask]) * advantages[mask]))


def _eos_token_ids(tokenizer: Any) -> set[int]:
    value = getattr(tokenizer, "eos_token_id", None)
    if value is None:
        return set()
    if isinstance(value, (list, tuple, set)):
        return {int(item) for item in value}
    return {int(value)}


def _sequence_finished(
    completion_tokens: Sequence[int], max_gen_len: int, eos_ids: set[int]
) -> bool:
    return len(completion_tokens) < max_gen_len or bool(
        completion_tokens and completion_tokens[-1] in eos_ids
    )


def _sampling_params(trio: Any, config: Mapping[str, Any], *, seed: int):
    training = config["training"]
    return trio.SamplingParams(
        max_tokens=int(training["max_gen_len"]),
        seed=int(seed),
        temperature=float(training["temperature"]),
        top_k=int(training["top_k"]),
        top_p=float(training["top_p"]),
    )


def _collect_rollouts(
    trio: Any,
    sampling_client: Any,
    tokenizer: Any,
    examples: Sequence[CountdownExample],
    config: Mapping[str, Any],
    *,
    step: int,
) -> list[RemoteRollout]:
    training = config["training"]
    encoded = [
        encode_countdown_prompt(
            tokenizer,
            example,
            max_prompt_len=int(training["max_prompt_len"]),
        )
        for example in examples
    ]
    futures = []
    base_seed = int(training["random_seed"]) + step * 1_000_003
    for offset, ((_, prompt_tokens), example) in enumerate(zip(encoded, examples)):
        future = sampling_client.sample(
            prompt=trio.ModelInput.from_ints(list(prompt_tokens)),
            sampling_params=_sampling_params(trio, config, seed=base_seed + offset),
            num_samples=int(training["num_answers_per_question"]),
        )
        futures.append((example, encoded[offset], future))

    eos_ids = _eos_token_ids(tokenizer)
    max_gen_len = int(training["max_gen_len"])
    rollouts: list[RemoteRollout] = []
    for example, (prompt_text, prompt_tokens), future in futures:
        result = future.result()
        sequences = _field(result, "sequences", [])
        if len(sequences) != int(training["num_answers_per_question"]):
            raise RuntimeError(
                "PyTRIO returned an unexpected sample count for question "
                f"{example.index}: {len(sequences)}."
            )
        for sequence in sequences:
            completion_text = str(_field(sequence, "text", ""))
            completion_tokens = tuple(
                int(value) for value in _field(sequence, "tokens", [])
            )
            if not completion_tokens:
                continue
            completion_logprobs = coerce_completion_logprobs(
                _field(sequence, "logprobs", []),
                expected_length=len(completion_tokens),
            )
            is_finished = _sequence_finished(completion_tokens, max_gen_len, eos_ids)
            if bool(training["skip_unfinished_episodes"]) and not is_finished:
                continue
            reward = reward_function(
                response=completion_text,
                numbers=list(example.numbers),
                target=example.target,
                end_token=getattr(tokenizer, "eos_token", None),
            )
            rollouts.append(
                RemoteRollout(
                    group_id=example.index,
                    prompt_text=prompt_text,
                    prompt_tokens=prompt_tokens,
                    completion_text=completion_text,
                    completion_tokens=completion_tokens,
                    completion_logprobs=completion_logprobs,
                    raw_reward=float(reward["reward"]),
                    answer_reward=float(reward["reward_info"]["answer_reward"]),
                    format_reward=float(reward["reward_info"]["format_reward"]),
                    is_finished=is_finished,
                )
            )
    if not rollouts:
        raise RuntimeError("PyTRIO sampling produced no usable rollouts.")
    return rollouts


def _evaluate(
    trio: Any,
    sampling_client: Any,
    tokenizer: Any,
    examples: Sequence[CountdownExample],
    config: Mapping[str, Any],
    *,
    step: int,
) -> float:
    training = config["training"]
    selected = list(examples[: int(training["eval_questions"])])
    if not selected:
        return float("nan")
    futures = []
    for offset, example in enumerate(selected):
        _, prompt_tokens = encode_countdown_prompt(
            tokenizer,
            example,
            max_prompt_len=int(training["max_prompt_len"]),
        )
        params = trio.SamplingParams(
            max_tokens=int(training["max_gen_len"]),
            seed=int(training["random_seed"]) + step * 2_000_003 + offset,
            temperature=float(training["temperature"]),
            top_k=int(training["top_k"]),
            top_p=float(training["top_p"]),
        )
        futures.append(
            (
                example,
                sampling_client.sample(
                    prompt=trio.ModelInput.from_ints(list(prompt_tokens)),
                    sampling_params=params,
                    num_samples=1,
                ),
            )
        )
    successes = []
    for example, future in futures:
        result = future.result()
        sequence = _field(result, "sequences", [])[0]
        reward = reward_function(
            response=str(_field(sequence, "text", "")),
            numbers=list(example.numbers),
            target=example.target,
            end_token=getattr(tokenizer, "eos_token", None),
        )
        successes.append(float(reward["reward_info"]["answer_reward"]))
    return float(np.mean(successes))


def _adam_params(trio: Any, config: Mapping[str, Any]):
    optimizer = config["optimizer"]
    return trio.AdamParams(
        learning_rate=float(optimizer["learning_rate"]),
        beta1=float(optimizer["beta1"]),
        beta2=float(optimizer["beta2"]),
        eps=float(optimizer["eps"]),
        weight_decay=float(optimizer["weight_decay"]),
        grad_clip_norm=float(optimizer["grad_clip_norm"]),
    )


def _checkpoint_uri(result: Any) -> str:
    path = _field(result, "path")
    if not path:
        raise RuntimeError("PyTRIO save_state did not return a checkpoint path.")
    return str(path)


def _write_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _save_responses(path: Path, step: int, rollouts: Sequence[RemoteRollout]) -> None:
    for rollout in rollouts:
        _write_jsonl(
            path,
            {
                "step": step,
                "group_id": rollout.group_id,
                "response": rollout.completion_text,
                "reward": rollout.raw_reward,
                "answer_reward": rollout.answer_reward,
                "format_reward": rollout.format_reward,
                "response_tokens": len(rollout.completion_tokens),
                "is_finished": rollout.is_finished,
            },
        )


def run(
    config_path: str,
    *,
    resume_state_path: str | None = None,
    max_steps: int | None = None,
    additional_steps: int | None = None,
    list_models: bool = False,
    check_only: bool = False,
    env_file: str | None = None,
) -> None:
    if max_steps is not None and additional_steps is not None:
        raise ValueError("--max-steps and --additional-steps are mutually exclusive.")
    if max_steps is not None and max_steps <= 0:
        raise ValueError("--max-steps must be greater than zero.")
    if additional_steps is not None and additional_steps <= 0:
        raise ValueError("--additional-steps must be greater than zero.")

    config = _load_config(config_path)
    loaded_env = _load_environment(config_path, env_file)
    if loaded_env is not None:
        print(f"Loaded environment variables from {loaded_env}")
    trio = _import_pytrio()
    service_client = trio.ServiceClient()
    supported_models = list(service_client.get_supported_models())
    if list_models:
        print("Supported PyTRIO models:")
        for model in supported_models:
            print(f"  - {model}")
        return

    base_model = str(config["pytrio"]["base_model"])
    if base_model not in supported_models:
        available = "\n  - ".join(supported_models) or "(none)"
        raise ValueError(
            f"PyTRIO model {base_model!r} is not available to this account.\n"
            f"Available models:\n  - {available}"
        )
    if check_only:
        print(f"PyTRIO connection OK; model is available: {base_model}")
        return

    train_examples = load_countdown_examples(
        config["data"]["path"],
        split="train",
        test_size=int(config["data"]["test_size"]),
    )
    eval_examples = load_countdown_examples(
        config["data"]["path"],
        split="test",
        test_size=int(config["data"]["test_size"]),
    )
    question_sampler = ResumableQuestionSampler(
        len(train_examples), int(config["training"]["random_seed"])
    )

    resume_state = load_run_state(resume_state_path) if resume_state_path else None
    if resume_state is not None:
        validate_resume_config(resume_state.config, config)
        question_sampler.load_state_dict(resume_state.sampler_state)
        training_client = (
            service_client.create_training_client_from_state_with_optimizer(
                path=resume_state.cloud_checkpoint_uri
            )
        )
        start_step = resume_state.step
        run_id = resume_state.run_id
        print(
            f"Resumed PyTRIO model and optimizer at step {start_step} from "
            f"{resume_state.cloud_checkpoint_uri}"
        )
    else:
        service = config["pytrio"]
        training_client = service_client.create_lora_training_client(
            base_model=base_model,
            rank=int(service["rank"]),
            seed=int(config["training"]["random_seed"]),
            train_mlp=bool(service["train_mlp"]),
            train_attn=bool(service["train_attn"]),
            train_unembed=bool(service["train_unembed"]),
        )
        start_step = 0
        run_id = datetime.now().strftime(r"%Y%m%d-%H%M%S")

    configured_stop = int(config["training"]["max_steps"])
    if additional_steps is not None:
        stop_step = start_step + additional_steps
    elif max_steps is not None:
        stop_step = max_steps
    else:
        stop_step = configured_stop
    if stop_step <= start_step:
        raise ValueError(
            f"Requested stop step {stop_step} must exceed restored step {start_step}."
        )

    tokenizer = training_client.get_tokenizer()
    output_dir = (
        Path(config["training"]["output_dir"])
        / (f"grpo-zero__pytrio-lora-r{int(config['pytrio']['rank'])}")
        / run_id
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    responses_path = output_dir / "responses.jsonl"
    latest_state_path = output_dir / "latest_state.json"
    print("Training objective=grpo_zero, tuning=pytrio_lora")
    print(f"Local run metadata will be written to {output_dir}")

    last_saved_step = start_step
    last_completed_step = start_step

    def save_checkpoint(step: int) -> Path:
        nonlocal last_saved_step
        name = (
            f"grpo-zero-pytrio-lora-r{int(config['pytrio']['rank'])}-"
            f"{run_id}-step-{step:06d}"
        )
        result = training_client.save_state(name=name).result()
        state = PyTrioRunState(
            step=step,
            run_id=run_id,
            cloud_checkpoint_uri=_checkpoint_uri(result),
            sampler_state=question_sampler.state_dict(),
            config=config,
        )
        state_path = output_dir / f"state_step_{step:06d}.json"
        save_run_state(state_path, state)
        save_run_state(latest_state_path, state)
        last_saved_step = step
        print(
            f"Saved PyTRIO Train checkpoint at step {step}: "
            f"{state.cloud_checkpoint_uri}"
        )
        return state_path

    try:
        for step in range(start_step + 1, stop_step + 1):
            started = time.time()
            indices = question_sampler.next_indices(
                int(config["training"]["num_questions_per_batch"])
            )
            examples = [train_examples[index] for index in indices]
            sampling_client = training_client.save_weights_and_get_sampling_client()
            rollouts = _collect_rollouts(
                trio,
                sampling_client,
                tokenizer,
                examples,
                config,
                step=step,
            )
            prepared = prepare_zero_grpo_batch(trio, rollouts)

            if prepared.datums:
                forward_result = training_client.forward_backward(
                    prepared.datums, "importance_sampling"
                ).result()
                loss = _importance_sampling_loss(forward_result, prepared.datums)
                optimizer_result = training_client.optim_step(
                    _adam_params(trio, config)
                ).result()
                optimizer_metrics = _field(optimizer_result, "metrics", {}) or {}
            else:
                loss = 0.0
                optimizer_metrics = {}
                print(
                    f"Step {step}: every reward group had zero variance; "
                    "skipped the optimizer update."
                )

            last_completed_step = step
            raw_rewards = np.asarray(
                [rollout.raw_reward for rollout in rollouts], dtype=np.float64
            )
            answer_rewards = np.asarray(
                [rollout.answer_reward for rollout in rollouts], dtype=np.float64
            )
            format_rewards = np.asarray(
                [rollout.format_reward for rollout in rollouts], dtype=np.float64
            )
            metrics: dict[str, Any] = {
                "step": step,
                "objective": "grpo_zero",
                "tuning_method": "pytrio_lora",
                "loss": loss,
                "mean_reward": float(raw_rewards.mean()),
                "std_reward": float(raw_rewards.std()),
                "success_rate/train": float(answer_rewards.mean()),
                "format_reward": float(format_rewards.mean()),
                "duration": time.time() - started,
                "num_questions": len(examples),
                "num_responses": len(rollouts),
                "num_finished_episodes": sum(
                    rollout.is_finished for rollout in rollouts
                ),
                "mean_response_len": float(
                    np.mean([len(rollout.completion_tokens) for rollout in rollouts])
                ),
                "total_response_tokens": prepared.total_completion_tokens,
                "groups/informative_rate": prepared.informative_group_rate,
                "groups/all_correct_rate": prepared.all_correct_group_rate,
                "groups/all_wrong_rate": prepared.all_wrong_group_rate,
                "entropy": None,
            }
            if isinstance(optimizer_metrics, Mapping):
                for key, value in optimizer_metrics.items():
                    if isinstance(value, (int, float, np.number)):
                        metrics[f"optimizer/{key}"] = float(value)

            checkpoint_interval = int(config["training"]["checkpoint_interval"])
            if step % checkpoint_interval == 0 or step == stop_step:
                save_checkpoint(step)

            eval_interval = int(config["training"]["eval_interval"])
            if eval_interval and step % eval_interval == 0:
                evaluation_client = (
                    training_client.save_weights_and_get_sampling_client()
                )
                metrics["success_rate/eval"] = _evaluate(
                    trio,
                    evaluation_client,
                    tokenizer,
                    eval_examples,
                    config,
                    step=step,
                )
                print(f"Eval success rate: {metrics['success_rate/eval']:.4f}")

            _write_jsonl(metrics_path, metrics)
            _save_responses(responses_path, step, rollouts)
            print(
                f"Step {step}, objective: grpo_zero, backend: pytrio, "
                f"mean_reward: {metrics['mean_reward']:.2f}, "
                f"train success_rate: {metrics['success_rate/train']:.2f}, "
                f"duration: {metrics['duration']:.2f}, entropy: unavailable"
            )
    except KeyboardInterrupt:
        if last_completed_step > last_saved_step:
            save_checkpoint(last_completed_step)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train Countdown Zero-GRPO with PyTRIO-managed LoRA compute."
    )
    parser.add_argument("--config", default="config_pytrio.yaml")
    parser.add_argument(
        "--env-file",
        default=None,
        help="Environment file; defaults to .env beside the config file.",
    )
    parser.add_argument(
        "--resume-state",
        default=None,
        help="Local JSON state containing the PyTRIO Train-checkpoint URI.",
    )
    step_group = parser.add_mutually_exclusive_group()
    step_group.add_argument("--max-steps", type=int, default=None)
    step_group.add_argument("--additional-steps", type=int, default=None)
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="Print models available to the current PyTRIO account and exit.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify login and configured model availability without training.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run(
        args.config,
        resume_state_path=args.resume_state,
        max_steps=args.max_steps,
        additional_steps=args.additional_steps,
        list_models=args.list_models,
        check_only=args.check_only,
        env_file=args.env_file,
    )


if __name__ == "__main__":
    main()
