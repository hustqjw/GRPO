import html
import random
import time
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from checkpointing import (
    ResumableRandomSampler,
    capture_rng_state,
    load_training_checkpoint,
    restore_rng_state,
    save_training_checkpoint,
    validate_resume_config,
)
from countdown_task import CountdownTasksDataset, reward_function
from grpo import rollout, update_policy
from optimizer import MemoryEfficientAdamW
from qwen2_model import Transformer
from tokenizer import Tokenizer


def evaluate(model, tokenizer, device, dtype, config):
    test_dataset = CountdownTasksDataset(
        data_path=config["data"]["path"],
        tokenizer=tokenizer,
        split="test",
        test_size=config["data"]["test_size"],
    )
    # We reduce the batch size by half as we want to
    # generate twice as long trajectories.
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
    resume_path: str | None = None,
    additional_steps: int | None = None,
    max_steps: int | None = None,
):
    from torch.utils.tensorboard.writer import SummaryWriter

    config_path = str(Path(config_path).expanduser().resolve())
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    if additional_steps is not None and additional_steps <= 0:
        raise ValueError("--additional-steps must be greater than zero.")
    if max_steps is not None and max_steps <= 0:
        raise ValueError("--max-steps must be greater than zero.")

    pretrained_model_path = Path(config["model"]["pretrained_model_path"])
    device = torch.device(config["model"]["device"])
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    dtype = dtype_map.get(config["model"]["dtype"], torch.bfloat16)
    torch.set_default_device(device)
    random_seed = int(config["training"]["random_seed"])
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    BATCH_SIZE = config["training"]["batch_size"]
    NUM_QUESTIONS_PER_BATCH = config["training"]["num_questions_per_batch"]
    NUM_ANSWERS_PER_QUESTION = BATCH_SIZE // NUM_QUESTIONS_PER_BATCH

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
        batch_size=NUM_QUESTIONS_PER_BATCH,
        num_workers=0,
    )

    model = Transformer.from_pretrained(pretrained_model_path, device=device).train()

    optimizer = MemoryEfficientAdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
        betas=config["training"]["betas"],
        enabled=config["training"]["memory_efficient_adamw"],
    )

    resume_state = None
    resolved_resume_path = None
    if resume_path is not None:
        resolved_resume_path = Path(resume_path).expanduser().resolve()
        if not resolved_resume_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {resolved_resume_path}")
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

    restored_rng_state = (
        capture_rng_state()
        if resume_state is not None and resume_state.exact
        else None
    )

    start_step = resume_state.step if resume_state is not None else 0
    if max_steps is not None and max_steps <= start_step:
        raise ValueError(
            f"--max-steps ({max_steps}) must be greater than the restored step "
            f"({start_step})."
        )
    stop_step = None
    if additional_steps is not None:
        stop_step = start_step + additional_steps
    elif max_steps is not None:
        stop_step = max_steps

    current_time = (
        resume_state.run_metadata.get("run_id")
        if resume_state is not None
        else None
    ) or datetime.now().strftime(r"%Y%m%d-%H%M%S")
    log_dir = (
        resume_state.run_metadata.get("log_dir")
        if resume_state is not None
        else None
    ) or f"{config['training']['log_dir']}/{current_time}"
    tb_writer = SummaryWriter(
        log_dir=log_dir,
        purge_step=start_step + 1 if resume_state is not None else None,
    )
    if restored_rng_state is not None:
        # TensorBoard initialization should not affect the resumed random stream.
        restore_rng_state(restored_rng_state)

    ckpt_dir = Path(config["training"]["ckpt_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    run_metadata = {
        "run_id": current_time,
        "log_dir": str(log_dir),
        "config_path": config_path,
        "resumed_from": str(resolved_resume_path) if resolved_resume_path else None,
    }

    last_saved_step = None

    def save_checkpoint(step: int) -> Path:
        nonlocal last_saved_step
        tb_writer.flush()
        output_file = ckpt_dir / f"ckpt_{step:06d}.pt"
        save_training_checkpoint(
            output_file,
            model=model,
            optimizer=optimizer,
            sampler=train_sampler,
            step=step,
            config=config,
            run_metadata=run_metadata,
        )
        last_saved_step = step
        print(f"Saved full training checkpoint to {output_file}")
        return output_file

    last_step = start_step
    start_time = time.time()
    try:
        for batch in train_dataloader:
            step = last_step + 1
            episodes = rollout(
                model=model,
                tokenizer=tokenizer,
                batch=batch,
                max_gen_len=config["training"]["max_gen_len"],
                num_answer_per_question=NUM_ANSWERS_PER_QUESTION,
                reward_function=reward_function,
                device=device,
                dtype=dtype,
            )
            if config["training"]["skip_unfinished_episodes"]:
                episodes = [episode for episode in episodes if episode.is_finished]
            results = update_policy(
                model=model,
                optimizer=optimizer,
                episodes=episodes,
                micro_batch_size=config["training"]["micro_batch_size"],
                pad_token_id=tokenizer.pad_token_id,
                max_grad_norm=config["training"]["max_grad_norm"],
                device=device,
                dtype=dtype,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            end_time = time.time()
            duration = end_time - start_time
            start_time = end_time

            # compute and log important metrics
            reward = [episode.reward for episode in episodes]
            formatted_reward = [
                episode.reward_info["format_reward"] for episode in episodes
            ]
            answer_reward = [
                episode.reward_info["answer_reward"] for episode in episodes
            ]
            num_finished_episodes = sum(episode.is_finished for episode in episodes)
            mean_reward = np.mean(reward)
            std_reward = np.std(reward)
            success_rate = np.mean(answer_reward)
            format_reward = np.mean(formatted_reward)
            grad_norm = results["grad_norm"]
            entropy = results["entropy"]
            lr = optimizer.param_groups[0]["lr"]
            loss = results["loss"]
            mean_response_len = np.mean(
                [len(episode.generated_token_ids) for episode in episodes]
            )
            print(
                f"\rStep {step}, mean_reward: {mean_reward:.2f}, "
                f"train success_rate: {success_rate:.2f}, "
                f"grad_norm: {grad_norm:.2f}, duration: {duration:.2f}, "
                f"num_finished_episodes: {num_finished_episodes}, "
                f"mean_response_len: {mean_response_len:.2f}, "
                f"entropy: {entropy:.2f}"
            )
            if step % config["training"]["eval_interval"] == 0:
                eval_success_rate = evaluate(model, tokenizer, device, dtype, config)
                print(f"\rEval success rate: {eval_success_rate:.2f}" + " " * 100)
                tb_writer.add_scalar("success_rate/eval", eval_success_rate, step)

            tb_writer.add_scalar("loss", loss, step)
            tb_writer.add_scalar("mean_reward", mean_reward, step)
            tb_writer.add_scalar("std_reward", std_reward, step)
            tb_writer.add_scalar("success_rate/train", success_rate, step)
            tb_writer.add_scalar("format_reward", format_reward, step)
            tb_writer.add_scalar("grad_norm", grad_norm, step)
            tb_writer.add_scalar("duration", duration, step)
            tb_writer.add_scalar("num_finished_episodes", num_finished_episodes, step)
            tb_writer.add_scalar("learning_rate", lr, step)
            tb_writer.add_scalar("mean_response_len", mean_response_len, step)
            tb_writer.add_scalar("entropy", entropy, step)
            for i, episode in enumerate(episodes):
                # TensorBoard treats text as markdown.
                text = html.escape(episode.text)
                tb_writer.add_text(f"text_{i}", f"<pre>{text}</pre>", step)

            last_step = step
            if step % config["training"]["ckpt_save_interval"] == 0:
                save_checkpoint(step)
            if stop_step is not None and step >= stop_step:
                break

        if last_step > start_step and last_saved_step != last_step:
            save_checkpoint(last_step)
        if stop_step is not None and last_step < stop_step:
            print(
                f"Training data was exhausted at step {last_step} before the "
                f"requested stop step {stop_step}."
            )
    finally:
        tb_writer.close()


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume from a full checkpoint or warm-start from a legacy weights-only checkpoint.",
    )
    step_group = parser.add_mutually_exclusive_group()
    step_group.add_argument(
        "--additional-steps",
        type=int,
        default=None,
        help="Run this many optimizer steps after the restored checkpoint step.",
    )
    step_group.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Stop when the global training step reaches this value.",
    )
    args = parser.parse_args()
    main(
        args.config,
        resume_path=args.resume,
        additional_steps=args.additional_steps,
        max_steps=args.max_steps,
    )
