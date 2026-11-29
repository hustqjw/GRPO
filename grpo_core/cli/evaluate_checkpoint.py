"""Evaluate a saved GRPO checkpoint on the Countdown test split.

The evaluator samples multiple responses per question so that accuracy and
exploration can be inspected together. Besides pass@1, it reports empirical
pass@k, self-consistency accuracy, response diversity, zero-variance reward
groups, EOS completion rate, response length, and mean token entropy.
"""

from __future__ import annotations

import argparse
import ast
import gc
import json
import math
import re
import time
from collections import Counter, defaultdict
from contextlib import nullcontext
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Dict, Iterable, List, Optional

import torch
import yaml
from torch.utils.data import DataLoader, Subset

from grpo_core.data.countdown import CountdownTasksDataset, reward_function
from grpo_core.data.types import MiniBatch
from grpo_core.models.qwen2 import Transformer
from grpo_core.models.tokenizer import Tokenizer
from grpo_core.training.checkpointing import load_model_weights_only
from grpo_core.training.lora import LoRAConfig, inject_lora, load_lora_state_dict


ANSWER_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
ALLOWED_EXPRESSION_PATTERN = re.compile(r"^[0-9+\-*/() ]+$")


def json_default(value: Any) -> Any:
    """Convert array/scalar objects from NumPy or similar libraries to JSON types."""
    to_list = getattr(value, "tolist", None)
    if callable(to_list):
        return to_list()
    item = getattr(value, "item", None)
    if callable(item):
        return item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a saved GRPO model checkpoint."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to a checkpoint written by train.py, for example ckpt/ckpt_001800.pt.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Training config used to locate the base model and test data.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=8,
        help="Number of sampled responses per question.",
    )
    parser.add_argument(
        "--question-batch-size",
        type=int,
        default=None,
        help="Questions per rollout batch. Defaults to roughly 128 total sequences per batch.",
    )
    parser.add_argument(
        "--max-gen-len",
        type=int,
        default=None,
        help="Maximum generated tokens per response. Defaults to 2x the training value.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature. Entropy is measured after applying this temperature.",
    )
    parser.add_argument(
        "--greedy",
        action="store_true",
        help="Use argmax decoding. Requires --num-samples 1.",
    )
    parser.add_argument(
        "--seed", type=int, default=1337, help="Random seed used for generation."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N test questions (useful for a smoke test).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device override, for example cuda, cuda:0, or cpu.",
    )
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float16", "float32"),
        default=None,
        help="Autocast dtype override.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory. Defaults to eval_results/<checkpoint>_<timestamp>.",
    )
    parser.add_argument(
        "--save-responses",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write every generated response to responses.jsonl.",
    )
    return parser.parse_args()


def resolve_from_config(config_path: Path, value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = config_path.parent / path
    return path.resolve()


def load_checkpoint_model(
    pretrained_model_path: Path,
    checkpoint_path: Path,
    device: torch.device,
) -> Transformer:
    print(f"Loading checkpoint from {checkpoint_path}")
    state = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    if not isinstance(state, dict):
        raise TypeError("Checkpoint must contain a model state_dict.")

    print(f"Loading base model from {pretrained_model_path}")
    model = Transformer.from_pretrained(pretrained_model_path, device=device)
    if "adapter_state_dict" in state:
        training_metadata = dict(state.get("training_metadata", {}))
        saved_config = dict(state.get("config", {}))
        base_initialization = training_metadata.get("base_initialization_checkpoint")
        if base_initialization:
            base_initialization_path = Path(base_initialization).expanduser()
            if not base_initialization_path.is_file():
                raise FileNotFoundError(
                    "The LoRA checkpoint depends on a full-model initialization "
                    f"checkpoint that is unavailable: {base_initialization_path}"
                )
            load_model_weights_only(base_initialization_path, model)
        lora_values = training_metadata.get("lora") or saved_config.get("lora")
        if not lora_values:
            raise ValueError("LoRA checkpoint is missing adapter configuration.")
        inject_lora(model, LoRAConfig.from_mapping(lora_values))
        load_lora_state_dict(model, state["adapter_state_dict"])
        print("Loaded LoRA adapter checkpoint.")
    else:
        model_state = state.get("model_state_dict", state)
        model.load_state_dict(model_state, strict=True)
    del state
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return model.eval()


@torch.inference_mode()
def rollout_with_statistics(
    model: Transformer,
    tokenizer: Tokenizer,
    batch: MiniBatch,
    max_gen_len: int,
    num_samples: int,
    temperature: float,
    greedy: bool,
    generator: torch.Generator,
    device: torch.device,
    dtype: torch.dtype,
) -> List[Dict[str, Any]]:
    """Generate responses and collect per-response entropy without a second forward pass."""
    eos_token = tokenizer.eos_token
    eos_token_id = tokenizer.eos_token_id
    pad_token_id = tokenizer.pad_token_id
    batch_size = len(batch.prefix) * num_samples
    prompt_lengths = [
        len(batch.prefix_token_ids[i])
        for i in range(len(batch.prefix))
        for _ in range(num_samples)
    ]
    min_prompt_len = min(prompt_lengths)
    max_prompt_len = max(prompt_lengths)
    total_len = max_prompt_len + max_gen_len

    tokens = torch.full(
        (batch_size, total_len), pad_token_id, dtype=torch.long, device=device
    )
    for question_index, token_ids in enumerate(batch.prefix_token_ids):
        for sample_index in range(num_samples):
            row = question_index * num_samples + sample_index
            tokens[row, : len(token_ids)] = torch.tensor(
                token_ids, dtype=torch.long, device=device
            )

    input_text_mask = tokens != pad_token_id
    eos_finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
    stopped = torch.zeros(batch_size, dtype=torch.bool, device=device)
    generated_counts = torch.zeros(batch_size, dtype=torch.long, device=device)
    entropy_sums = torch.zeros(batch_size, dtype=torch.float64, device=device)
    entropy_counts = torch.zeros(batch_size, dtype=torch.long, device=device)

    model.init_kv_cache(
        max_batch_size=batch_size,
        max_seq_len=total_len,
        device=device,
        dtype=dtype,
    )
    prev_pos = 0
    try:
        for cur_pos in range(min_prompt_len, total_len):
            autocast_context = (
                torch.autocast(device_type=device.type, dtype=dtype)
                if dtype != torch.float32
                else nullcontext()
            )
            with autocast_context:
                logits = model.inference(tokens[:, prev_pos:cur_pos], prev_pos)

            scaled_logits = logits[:, -1].float() / temperature
            log_probs = torch.log_softmax(scaled_logits, dim=-1)
            probs = log_probs.exp()
            token_entropy = -(probs * log_probs).sum(dim=-1)

            if greedy:
                next_token = torch.argmax(scaled_logits, dim=-1)
            else:
                next_token = torch.multinomial(
                    probs, num_samples=1, generator=generator
                ).squeeze(1)

            is_prompt_position = input_text_mask[:, cur_pos]
            can_generate = (
                ~is_prompt_position
                & ~stopped
                & (generated_counts < max_gen_len)
            )
            entropy_sums += torch.where(
                can_generate, token_entropy.double(), torch.zeros_like(entropy_sums)
            )
            entropy_counts += can_generate.long()

            next_token = torch.where(
                is_prompt_position, tokens[:, cur_pos], next_token
            )
            next_token = torch.where(
                is_prompt_position | can_generate,
                next_token,
                torch.full_like(next_token, pad_token_id),
            )
            tokens[:, cur_pos] = next_token

            generated_counts += can_generate.long()
            if eos_token_id is not None:
                eos_finished |= can_generate & (next_token == eos_token_id)
            stopped = eos_finished | (generated_counts >= max_gen_len)
            prev_pos = cur_pos
            if stopped.all():
                break

        tokens_list = tokens.cpu().tolist()
        finished_list = eos_finished.cpu().tolist()
        entropy_sum_list = entropy_sums.cpu().tolist()
        entropy_count_list = entropy_counts.cpu().tolist()
    finally:
        model.del_kv_cache()
        del tokens, input_text_mask
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    records: List[Dict[str, Any]] = []
    for question_index in range(len(batch.prefix)):
        for sample_index in range(num_samples):
            row = question_index * num_samples + sample_index
            generated_token_ids = tokens_list[row][prompt_lengths[row] :]
            if pad_token_id in generated_token_ids:
                generated_token_ids = generated_token_ids[
                    : generated_token_ids.index(pad_token_id)
                ]
            response = tokenizer.detokenize(generated_token_ids)
            rewards = reward_function(
                response=response,
                numbers=batch.numbers[question_index],
                target=batch.target[question_index],
                end_token=eos_token,
            )
            entropy_count = entropy_count_list[row]
            records.append(
                {
                    "numbers": [
                        int(value) for value in batch.numbers[question_index]
                    ],
                    "target": int(batch.target[question_index]),
                    "sample_index": sample_index,
                    "response": response,
                    "response_length": len(generated_token_ids),
                    "finished": bool(finished_list[row]),
                    "reward": float(rewards["reward"]),
                    "format_reward": float(
                        rewards["reward_info"]["format_reward"]
                    ),
                    "answer_reward": float(
                        rewards["reward_info"]["answer_reward"]
                    ),
                    "entropy_sum": float(entropy_sum_list[row]),
                    "entropy_count": int(entropy_count),
                    "mean_token_entropy": (
                        float(entropy_sum_list[row] / entropy_count)
                        if entropy_count
                        else 0.0
                    ),
                }
            )
    return records


def extract_answer(response: str) -> Optional[str]:
    match = ANSWER_PATTERN.search(response)
    if not match:
        return None
    answer = match.group(1).strip()
    return re.sub(r"\s+", "", answer) if answer else None


def evaluate_fraction_node(node: ast.AST) -> Fraction:
    if isinstance(node, ast.Expression):
        return evaluate_fraction_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return Fraction(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = evaluate_fraction_node(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp):
        left = evaluate_fraction_node(node.left)
        right = evaluate_fraction_node(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
    raise ValueError("Unsupported expression")


def expression_value(
    answer: Optional[str], numbers: Iterable[int]
) -> Optional[Fraction]:
    if not answer or not ALLOWED_EXPRESSION_PATTERN.fullmatch(answer):
        return None
    used_numbers = [int(value) for value in re.findall(r"\d+", answer)]
    if sorted(used_numbers) != sorted(numbers):
        return None
    try:
        tree = ast.parse(answer, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 64:
            return None
        return evaluate_fraction_node(tree)
    except (SyntaxError, ValueError, ZeroDivisionError):
        return None


def first_mode(values: Iterable[Fraction]) -> Optional[Fraction]:
    values = list(values)
    if not values:
        return None
    counts = Counter(values)
    largest_count = max(counts.values())
    return next(value for value in values if counts[value] == largest_count)


def summarize(
    records: List[Dict[str, Any]],
    checkpoint_path: Path,
    generation_config: Dict[str, Any],
    elapsed_seconds: float,
) -> Dict[str, Any]:
    groups: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[int(record["question_index"])].append(record)

    per_question = []
    for question_index in sorted(groups):
        group = groups[question_index]
        rewards = [item["reward"] for item in group]
        correct = [bool(item["answer_reward"]) for item in group]
        answers = [extract_answer(item["response"]) for item in group]
        values = [
            value
            for value in (
                expression_value(answer, group[0]["numbers"])
                for answer in answers
            )
            if value is not None
        ]
        majority_value = first_mode(values)
        target = Fraction(int(group[0]["target"]))
        per_question.append(
            {
                "question_index": question_index,
                "numbers": group[0]["numbers"],
                "target": int(group[0]["target"]),
                "pass_at_k": any(correct),
                "all_correct": all(correct),
                "all_wrong": not any(correct),
                "reward_std": pstdev(rewards),
                "unique_response_ratio": len(
                    {item["response"] for item in group}
                )
                / len(group),
                "unique_answer_ratio": len(
                    {answer if answer is not None else "<missing>" for answer in answers}
                )
                / len(group),
                "majority_vote_correct": majority_value == target,
                "majority_vote_available": majority_value is not None,
            }
        )

    total_entropy_count = sum(item["entropy_count"] for item in records)
    total_entropy = sum(item["entropy_sum"] for item in records)
    pass_at_1 = mean(item["answer_reward"] for item in records)
    return {
        "checkpoint": str(checkpoint_path),
        "evaluated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "elapsed_seconds": elapsed_seconds,
        "generation": generation_config,
        "num_questions": len(groups),
        "num_responses": len(records),
        "metrics": {
            "pass_at_1": pass_at_1,
            "pass_at_k": mean(item["pass_at_k"] for item in per_question),
            "majority_vote_accuracy": mean(
                item["majority_vote_correct"] for item in per_question
            ),
            "majority_vote_coverage": mean(
                item["majority_vote_available"] for item in per_question
            ),
            "mean_raw_reward": mean(item["reward"] for item in records),
            "mean_format_reward": mean(
                item["format_reward"] for item in records
            ),
            "completion_rate": mean(item["finished"] for item in records),
            "mean_response_length": mean(
                item["response_length"] for item in records
            ),
            "mean_token_entropy": (
                total_entropy / total_entropy_count if total_entropy_count else 0.0
            ),
            "mean_unique_response_ratio": mean(
                item["unique_response_ratio"] for item in per_question
            ),
            "mean_unique_answer_ratio": mean(
                item["unique_answer_ratio"] for item in per_question
            ),
            "zero_reward_std_group_ratio": mean(
                math.isclose(item["reward_std"], 0.0, abs_tol=1e-12)
                for item in per_question
            ),
            "all_correct_group_ratio": mean(
                item["all_correct"] for item in per_question
            ),
            "all_wrong_group_ratio": mean(
                item["all_wrong"] for item in per_question
            ),
        },
        "per_question": per_question,
    }


def print_summary(summary: Dict[str, Any]) -> None:
    metrics = summary["metrics"]
    k = summary["generation"]["num_samples"]
    print("\n\nEvaluation summary")
    print(f"  Questions:                 {summary['num_questions']}")
    print(f"  Responses:                 {summary['num_responses']}")
    print(f"  pass@1:                    {metrics['pass_at_1']:.4f}")
    print(f"  pass@{k}:                    {metrics['pass_at_k']:.4f}")
    print(
        f"  Majority-vote accuracy:    {metrics['majority_vote_accuracy']:.4f}"
    )
    print(f"  Mean raw reward:           {metrics['mean_raw_reward']:.4f}")
    print(f"  EOS completion rate:       {metrics['completion_rate']:.4f}")
    print(f"  Mean response length:      {metrics['mean_response_length']:.2f}")
    print(f"  Mean token entropy:        {metrics['mean_token_entropy']:.4f}")
    print(
        "  Unique response ratio:    "
        f"{metrics['mean_unique_response_ratio']:.4f}"
    )
    print(
        "  Unique answer ratio:      "
        f"{metrics['mean_unique_answer_ratio']:.4f}"
    )
    print(
        "  Zero-reward-std groups:   "
        f"{metrics['zero_reward_std_group_ratio']:.4f}"
    )
    print(f"  All-correct groups:        {metrics['all_correct_group_ratio']:.4f}")
    print(f"  All-wrong groups:          {metrics['all_wrong_group_ratio']:.4f}")


def main() -> None:
    args = parse_args()
    if args.num_samples < 1:
        raise ValueError("--num-samples must be at least 1.")
    if args.temperature <= 0:
        raise ValueError("--temperature must be positive.")
    if args.greedy and args.num_samples != 1:
        raise ValueError("Greedy decoding requires --num-samples 1.")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be at least 1.")

    config_path = Path(args.config).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    checkpoint_path = resolve_from_config(config_path, args.checkpoint)
    pretrained_model_path = resolve_from_config(
        config_path, config["model"]["pretrained_model_path"]
    )
    data_path = resolve_from_config(config_path, config["data"]["path"])
    for required_path, label in (
        (checkpoint_path, "checkpoint"),
        (pretrained_model_path, "pretrained model"),
        (data_path, "dataset"),
    ):
        if not required_path.exists():
            raise FileNotFoundError(f"{label} not found: {required_path}")

    device = torch.device(args.device or config["model"]["device"])
    dtype_name = args.dtype or config["model"]["dtype"]
    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[dtype_name]
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")

    max_gen_len = args.max_gen_len or config["training"]["max_gen_len"] * 2
    if max_gen_len < 1:
        raise ValueError("--max-gen-len must be at least 1.")
    target_sequences_per_batch = max(1, config["training"]["batch_size"] // 2)
    question_batch_size = args.question_batch_size or max(
        1, target_sequences_per_batch // args.num_samples
    )

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)

    tokenizer = Tokenizer(str(pretrained_model_path / "tokenizer.json"))
    dataset = CountdownTasksDataset(
        data_path=str(data_path),
        tokenizer=tokenizer,
        split="test",
        test_size=config["data"]["test_size"],
    )
    if args.limit is not None:
        dataset = Subset(dataset, range(min(args.limit, len(dataset))))
    dataloader = DataLoader(
        dataset,
        shuffle=False,
        batch_size=question_batch_size,
        collate_fn=CountdownTasksDataset.collate_fn,
        drop_last=False,
    )

    model = load_checkpoint_model(
        pretrained_model_path=pretrained_model_path,
        checkpoint_path=checkpoint_path,
        device=device,
    )

    print(
        f"Evaluating {len(dataset)} questions with {args.num_samples} "
        f"response(s) each on {device}"
    )
    start_time = time.time()
    records: List[Dict[str, Any]] = []
    question_offset = 0
    for batch in dataloader:
        batch_records = rollout_with_statistics(
            model=model,
            tokenizer=tokenizer,
            batch=batch,
            max_gen_len=max_gen_len,
            num_samples=args.num_samples,
            temperature=args.temperature,
            greedy=args.greedy,
            generator=generator,
            device=device,
            dtype=dtype,
        )
        # Assign stable question ids independently of the sample index.
        for local_index, record in enumerate(batch_records):
            record["question_index"] = question_offset + (
                local_index // args.num_samples
            )
        records.extend(batch_records)
        question_offset += len(batch.prefix)
        print(
            f"\rEvaluated {question_offset:>4d}/{len(dataset):>4d} questions",
            end="",
            flush=True,
        )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_seconds = time.time() - start_time
    generation_config = {
        "num_samples": args.num_samples,
        "max_gen_len": max_gen_len,
        "temperature": args.temperature,
        "greedy": args.greedy,
        "seed": args.seed,
        "question_batch_size": question_batch_size,
        "device": str(device),
        "dtype": dtype_name,
    }
    summary = summarize(
        records=records,
        checkpoint_path=checkpoint_path,
        generation_config=generation_config,
        elapsed_seconds=elapsed_seconds,
    )
    print_summary(summary)

    if args.output_dir:
        output_dir = Path(args.output_dir).expanduser()
        if not output_dir.is_absolute():
            output_dir = config_path.parent / output_dir
    else:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output_dir = (
            config_path.parent
            / "eval_results"
            / f"{checkpoint_path.stem}_{timestamp}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
            default=json_default,
        )
    if args.save_responses:
        responses_path = output_dir / "responses.jsonl"
        with responses_path.open("w", encoding="utf-8") as file:
            for record in records:
                output_record = {
                    key: value
                    for key, value in record.items()
                    if key not in {"entropy_sum", "entropy_count"}
                }
                file.write(
                    json.dumps(
                        output_record,
                        ensure_ascii=False,
                        default=json_default,
                    )
                    + "\n"
                )
        print(f"  Responses:                 {responses_path}")
    print(f"  Summary:                   {summary_path}")


if __name__ == "__main__":
    main()
