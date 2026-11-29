# EG-GRPO 实验复现指南

相关文档：[算法与项目实现](algorithm.md) · [训练与评估报告](results.md) · [文档索引](../README.md)

## 1. 复现目标

本文用于复现以下实验：

```text
Qwen2.5-3B-Instruct
+ EG-GRPO
+ LoRA rank 32
+ Countdown 3–4 数字任务
+ 800 training steps
+ temperature 1.0 / num_samples 8 evaluation
```

本文只记录 EG-GRPO 主实验，不包含其他训练目标或其他后端。

## 2. 目录与依赖

服务器项目目录：

```text
/home/qianjiawei/python_work/LLM/GRPO
```

关键外部路径：

```text
基础模型：/data/qianjiawei/Qwen2.5-3B-Instruct
checkpoint：/data/qianjiawei/GRPO/ckpt
TensorBoard 日志：/data/qianjiawei/GRPO/logs
数据集：./GRPO-Zero/Countdown-Tasks-3to4
```

项目要求 Python 3.11 或更高版本，依赖由 `pyproject.toml` 和 `uv.lock` 固定。初始化环境：

```bash
cd /home/qianjiawei/python_work/LLM/GRPO
uv sync --no-dev --frozen
```

之后统一通过以下形式运行，以复用项目 `.venv` 和 uv 缓存：

```bash
uv run --no-dev --frozen python ...
```

## 3. 本次实验配置

基础配置文件是 `configs/local_24gb.yaml`。需要特别注意，该文件当前默认写的是 `grpo_zero` 和 `full`；本次 EG-GRPO LoRA 实验依靠命令行参数覆盖：

```text
--loss-type eg_grpo
--tuning-method lora
--lora-rank 32
```

如果遗漏这些参数，运行的就不是本文记录的实验。

主要有效设置如下：

| 配置 | 数值 |
|---|---:|
| dtype | bfloat16 |
| max prompt length | 256 |
| max generation length | 1024 |
| responses per step | 256 |
| questions per step | 32 |
| responses per question | 8 |
| micro batch size | 2 |
| learning rate | 1e-5 |
| max grad norm | 1.0 |
| KL beta | 0.01 |
| EG policy epochs | 1（由当前实现固定） |
| EG low fraction | 0.2 |
| EG high fraction | 0.5 |
| EG kappa | 1.0 |
| LoRA rank | 32 |
| LoRA alpha | 64 |
| LoRA dropout | 0 |
| checkpoint interval | 20 steps |
| online eval interval | 10 steps |

`memory_efficient_adamw=true` 会把优化器状态放到 CPU，降低显存占用。`skip_unfinished_episodes=false` 表示未正常结束的 rollout 也参与奖励计算和训练。

虽然配置文件中的通用 `policy_epochs` 为 2，但当前代码只对 clipped 目标使用该值；EG-GRPO 每个 rollout batch 实际执行 1 个 policy epoch。

## 4. 从头训练

在项目目录运行：

```bash
uv run --no-dev --frozen python train.py \
  --config configs/local_24gb.yaml \
  --loss-type eg_grpo \
  --tuning-method lora \
  --lora-rank 32 \
  --max-steps 800
```

启动后应看到类似信息：

```text
Injected LoRA into 252 modules; trainable parameters: 59,867,136/3,145,805,824 (1.903%).
Training objective=eg_grpo, tuning=lora, reference=lora_base
```

输出目录形式为：

```text
/data/qianjiawei/GRPO/ckpt/eg_grpo__lora-r32/<run_id>/
```

checkpoint 文件形式为：

```text
ckpt_000720__eg_grpo__lora-r32.pt
ckpt_000780__eg_grpo__lora-r32.pt
ckpt_000800__eg_grpo__lora-r32.pt
```

## 5. 从 checkpoint 精确恢复

从 step 800 继续训练 100 步：

```bash
uv run --no-dev --frozen python train.py \
  --config configs/local_24gb.yaml \
  --resume /data/qianjiawei/GRPO/ckpt/eg_grpo__lora-r32/<run_id>/ckpt_000800__eg_grpo__lora-r32.pt \
  --loss-type eg_grpo \
  --tuning-method lora \
  --lora-rank 32 \
  --additional-steps 100
```

新版 checkpoint 会恢复：

- LoRA adapter；
- AdamW 一阶矩和二阶矩；
- sampler 排列和游标；
- Python、NumPy、PyTorch CPU/CUDA RNG；
- step、run id、日志目录和 checkpoint 目录。

成功时应显示：

```text
Restored step 800 (exact resume).
```

如果显示 `weights-only warm start`，说明 checkpoint 是旧版权重文件，不能保证训练轨迹连续。精确 resume 不允许修改会改变优化轨迹的核心配置，包括 loss type、LoRA 参数、batch、generation length、KL 和 EG-GRPO mask 参数。

因为当前 `configs/local_24gb.yaml` 的文件内默认值不是 EG-GRPO LoRA，resume 时仍须保留 `--loss-type eg_grpo`、`--tuning-method lora` 和 `--lora-rank 32`。checkpoint 会验证这些最终生效的配置是否与保存时一致。

## 6. 正式 `num_samples=8` 评估

本次报告使用的 run id 是 `20261125-001428`。执行：

```bash
cd /home/qianjiawei/python_work/LLM/GRPO

RUN_DIR="/data/qianjiawei/GRPO/ckpt/eg_grpo__lora-r32/20261125-001428"
EVAL_DIR="/home/qianjiawei/python_work/LLM/GRPO/eval_results"

mkdir -p "$EVAL_DIR"

for STEP in 720 780 800; do
  STEP_PADDED=$(printf "%06d" "$STEP");

  CHECKPOINT="$RUN_DIR/ckpt_${STEP_PADDED}__eg_grpo__lora-r32.pt"
  OUTPUT_DIR="$EVAL_DIR/eg_grpo_step${STEP}_sample8_t1_seed1337"

  echo "Evaluating: $CHECKPOINT"

  uv run --no-dev --frozen python evaluate_checkpoint.py \
    --checkpoint "$CHECKPOINT" \
    --config configs/local_24gb.yaml \
    --num-samples 8 \
    --temperature 1.0 \
    --max-gen-len 2048 \
    --question-batch-size 8 \
    --seed 1337 \
    --device cuda:0 \
    --dtype bfloat16 \
    --output-dir "$OUTPUT_DIR"
done
```

不要在变量赋值和 `uv run` 之间只放空格。若将循环压缩成一行，`STEP_PADDED=$(...)` 后必须保留分号，否则 shell 可能在展开 checkpoint 路径时继续使用旧变量值。

## 7. 显存与批量设置

`question-batch-size=8` 且 `num-samples=8` 时，一次 rollout 实际包含 64 条生成序列：

```text
8 questions × 8 responses = 64 sequences
```

该设置已在 24GB GPU 上完成评估。如果出现 OOM，将问题 batch 降至 4：

```text
--question-batch-size 4
```

这只改变执行批量，不改变每道题的采样数和统计定义。在本次机器上，三个 checkpoint 分别耗时约 12.4–13.6 分钟。

## 8. 结果文件

每个评估目录包含：

```text
summary.json
responses.jsonl
```

对应目录为：

```text
eval_results/eg_grpo_step720_sample8_t1_seed1337/
eval_results/eg_grpo_step780_sample8_t1_seed1337/
eval_results/eg_grpo_step800_sample8_t1_seed1337/
```

`summary.json` 保存配置、checkpoint 路径、汇总指标和逐题统计；`responses.jsonl` 保存 1024 条完整响应及其长度、EOS、奖励和 token entropy。

项目 `.gitignore` 已排除临时 `eval_results/`、新增的 `*.jsonl` 和模型权重。经过核验的正式结果保存在 `results/evaluations/eg_grpo/`。

## 9. 预期结果核对

相同 checkpoint、代码、数据、设备随机数实现和 seed 下，预期核心结果为：

| Step | Responses | 单次采样成功率 | pass@8 | 多数投票 | EOS completion |
|---:|---:|---:|---:|---:|---:|
| 720 | 1024 | 54.00% | 70.31% | 63.28% | 99.90% |
| 780 | 1024 | 54.39% | 74.22% | 61.72% | 100% |
| 800 | 1024 | 56.05% | 73.44% | 65.63% | 100% |

GPU、PyTorch、采样实现或数据顺序变化时，逐条响应可能不同，因此复现时应同时核对 commit、配置、seed 和 checkpoint metadata，而不应只核对文件名。

## 10. 复现实验清单

开始运行前确认：

- [ ] 当前目录是正确的服务器项目目录；
- [ ] `uv.lock` 未改变；
- [ ] 基础模型路径存在；
- [ ] Countdown 数据路径存在；
- [ ] 命令包含 `--loss-type eg_grpo`；
- [ ] 命令包含 `--tuning-method lora`；
- [ ] LoRA rank 为 32；
- [ ] checkpoint 文件名与内部 step 一致；
- [ ] 正式评估使用 `num_samples=8` 和 `temperature=1.0`；
- [ ] 输出目录包含 step、采样数、温度和 seed；
- [ ] 保存当前 Git commit hash 和 `git status --short` 输出。
