"""Convenience entry point that defaults to LoRA while sharing train.py."""

from train import run_cli


if __name__ == "__main__":
    run_cli(default_tuning_method="lora")
