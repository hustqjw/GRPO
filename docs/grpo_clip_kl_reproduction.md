# Clipped GRPO + KL 实验复现指南

相关文档：[算法与项目实现](grpo_clip_kl_algorithm.md) · [训练与评估报告](grpo_clip_kl_experiment_report.md) · [文档索引](README.md)

## 1. 复现目标

本文用于复现：

```text
Qwen2.5-3B-Instruct
+ clipped GRPO
+ KL to LoRA base
+ LoRA rank 32
+ Countdown 3–4 数字任务
+ 700 training steps
+ temperature 1.0 / num_samples 8 evaluation
```

## 2. 路径与依赖

服务器项目目录：

```text
/home/qianjiawei/python_work/LLM/GRPO
```

关键路径：

```text
基础模型：/data/qianjiawei/Qwen2.5-3B-Instruct
checkpoint：/data/qianjiawei/GRPO/ckpt
TensorBoard 日志：/data/qianjiawei/GRPO/logs
数据集：./GRPO-Zero/Countdown-Tasks-3to4
```

初始化项目环境：

```bash
cd /home/qianjiawei/python_work/LLM/GRPO
uv sync --no-dev --frozen
```

之后使用：

```bash
uv run --no-dev --frozen python ...
```

## 3. 有效训练配置

`config_24GB.yaml` 当前文件内默认值不是本实验目标，因此命令必须包含：

```text
--loss-type grpo_clip_kl
--tuning-method lora
--lora-rank 32
```

主要配置如下：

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
| clip epsilon | 0.2 |
| KL beta | 0.01 |
| policy epochs | 2 |
| reference mode | lora_base |
| LoRA rank | 32 |
| LoRA alpha | 64 |
| LoRA dropout | 0 |
| checkpoint interval | 20 steps |
| online eval interval | 10 steps |

`memory_efficient_adamw=true` 将优化器状态放在 CPU。`skip_unfinished_episodes=false` 表示未正常结束的 rollout 仍参与奖励和训练。

## 4. 从头训练

```bash
cd /home/qianjiawei/python_work/LLM/GRPO

uv run --no-dev --frozen python train.py \
  --config config_24GB.yaml \
  --loss-type grpo_clip_kl \
  --tuning-method lora \
  --lora-rank 32 \
  --max-steps 700
```

启动后应显示：

```text
Injected LoRA into 252 modules; trainable parameters: 59,867,136/3,145,805,824 (1.903%).
Training objective=grpo_clip_kl, tuning=lora, reference=lora_base
```

checkpoint 目录形式为：

```text
/data/qianjiawei/GRPO/ckpt/grpo_clip_kl__lora-r32/<run_id>/
```

文件形式为：

```text
ckpt_000500__grpo_clip_kl__lora-r32.pt
ckpt_000660__grpo_clip_kl__lora-r32.pt
ckpt_000700__grpo_clip_kl__lora-r32.pt
```

## 5. 精确 resume

从 step 700 继续 100 步：

```bash
uv run --no-dev --frozen python train.py \
  --config config_24GB.yaml \
  --resume /data/qianjiawei/GRPO/ckpt/grpo_clip_kl__lora-r32/<run_id>/ckpt_000700__grpo_clip_kl__lora-r32.pt \
  --loss-type grpo_clip_kl \
  --tuning-method lora \
  --lora-rank 32 \
  --additional-steps 100
```

成功时应显示：

```text
Restored step 700 (exact resume).
```

新版 checkpoint 会恢复 LoRA adapter、优化器状态、sampler、RNG、step 和 run metadata。若显示 `weights-only warm start`，说明不是严格恢复。

因为基础配置文件内的默认 loss 和 tuning method 不同，resume 时仍必须保留上述 CLI override。checkpoint 会验证最终生效配置是否与保存时一致。

## 6. TensorBoard 日志去重

本次运行产生的 event 范围为：

```text
1–79
61–126
121–155
141–490
481–700
```

较新的文件会从较早 checkpoint 重新开始。分析主路径时应按以下边界覆盖：

```text
1–60
61–120
121–140
141–480
481–700
```

如果只是查看最新曲线，可以让 TensorBoard 清理 orphaned data；如果需要审计所有分叉，应把每个 event 文件放入单独 run 子目录，不要把重叠值平均。

## 7. 正式 `num_samples=8` 评估

先查看实际 run id：

```bash
ls -1dt /data/qianjiawei/GRPO/ckpt/grpo_clip_kl__lora-r32/*/
```

然后执行：

```bash
cd /home/qianjiawei/python_work/LLM/GRPO

RUN_DIR="/data/qianjiawei/GRPO/ckpt/grpo_clip_kl__lora-r32/<run_id>"
EVAL_DIR="/home/qianjiawei/python_work/LLM/GRPO/eval_results"

mkdir -p "$EVAL_DIR"

for STEP in 500 660 700; do
  STEP_PADDED=$(printf "%06d" "$STEP");

  CHECKPOINT="$RUN_DIR/ckpt_${STEP_PADDED}__grpo_clip_kl__lora-r32.pt"
  OUTPUT_DIR="$EVAL_DIR/grpo_clip_kl_step${STEP}_sample8_t1_seed1337"

  if [[ ! -f "$CHECKPOINT" ]]; then
    echo "Missing checkpoint: $CHECKPOINT"
    exit 1
  fi

  echo "Evaluating: $CHECKPOINT"

  uv run --no-dev --frozen python evaluate_checkpoint.py \
    --checkpoint "$CHECKPOINT" \
    --config config_24GB.yaml \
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

`STEP_PADDED=$(...)` 后的分号不能省略，否则压缩成单行执行时可能继续使用旧变量值。

## 8. 显存和运行时间

`question-batch-size=8` 与 `num-samples=8` 表示一次生成 64 条序列。该设置已在 24GB GPU 上完成评估。若 OOM，改为：

```text
--question-batch-size 4
```

三个 checkpoint 实测分别耗时约 13.5–14.8 分钟，总计约 43 分钟。执行批量变化不会改变每题采样数和指标定义。

## 9. 结果文件

目录应为：

```text
eval_results/grpo_clip_kl_step500_sample8_t1_seed1337/
eval_results/grpo_clip_kl_step660_sample8_t1_seed1337/
eval_results/grpo_clip_kl_step700_sample8_t1_seed1337/
```

每个目录包含：

```text
summary.json
responses.jsonl
```

`summary.json` 保存汇总指标和逐题统计；`responses.jsonl` 保存 1024 条响应及其答案奖励、格式奖励、EOS、长度和 entropy。

## 10. 预期结果

| Step | Responses | 单次采样成功率 | pass@8 | 多数投票 | EOS completion |
|---:|---:|---:|---:|---:|---:|
| 500 | 1024 | 58.89% | 77.34% | 67.97% | 99.90% |
| 660 | 1024 | 59.47% | 78.13% | 68.75% | 99.90% |
| 700 | 1024 | 59.67% | 75.78% | 68.75% | 100% |

不同 GPU、PyTorch、采样实现或数据顺序可能产生不同响应。复现时应同时核对 commit、配置、seed、checkpoint metadata 和测试集顺序。

## 11. 复现清单

- [ ] 项目目录和 `uv.lock` 正确；
- [ ] 基础模型与数据集路径存在；
- [ ] 命令包含 `--loss-type grpo_clip_kl`；
- [ ] 命令包含 `--tuning-method lora`；
- [ ] LoRA rank 为 32；
- [ ] policy epochs 为 2；
- [ ] reference mode 为 `lora_base`；
- [ ] checkpoint 文件名、内部 step 和 run id 一致；
- [ ] 正式评估使用 `num_samples=8` 和 `temperature=1.0`；
- [ ] 输出目录记录 step、采样数、温度和 seed；
- [ ] 保存当前 Git commit hash 与 `git status --short`。
