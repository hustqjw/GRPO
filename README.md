# GRPO 数学推理训练项目

这是一个面向 Countdown 数学任务的轻量级 GRPO 训练项目。项目基于自定义 Qwen2 模型实现，支持三种策略目标、全参数或 LoRA 微调、完整 checkpoint 恢复，以及多样本 checkpoint 评估。

当前实验以 `Qwen2.5-3B-Instruct` 和 Countdown 3–4 数字任务为主，重点比较 EG-GRPO 与带 clipping、KL 约束的 GRPO。

## 主要能力

- 三种可选训练目标：`grpo_zero`、`grpo_clip_kl`、`eg_grpo`；
- 两种微调方式：全参数微调和 LoRA；
- PPO 风格 clipped surrogate 与 reference KL；
- EG-GRPO 的低熵 token 屏蔽和高熵 token 奖励；
- 训练状态完整保存，包括模型或 adapter、优化器、sampler 和 RNG；
- 从新版 checkpoint 精确恢复训练；
- 计算单次采样成功率、`pass@k`、多数投票、熵、答案多样性等评估指标；
- 可选 PyTRIO 云端 LoRA 训练入口。

## 项目结构

```text
.
├── train.py                       # 本地训练入口
├── train_pytrio.py                # PyTRIO 云端训练入口
├── evaluate_checkpoint.py         # checkpoint 评估
├── grpo.py                        # rollout、优势标准化和策略更新
├── objectives.py                  # 三种训练目标
├── countdown_task.py              # 数据集、prompt 和奖励函数
├── lora.py                        # LoRA 注入与 adapter 管理
├── checkpointing.py               # checkpoint 保存与恢复
├── qwen2_model.py                 # Qwen2 模型实现
├── optimizer.py                   # 显存友好的 AdamW
├── config_24GB.yaml               # 24GB GPU 本地训练配置
├── config_pytrio.yaml             # PyTRIO 配置
├── docs/                          # 算法、实验报告和复现指南
└── tests/                         # 测试
```

## 训练目标

| 参数值 | 说明 |
|---|---|
| `grpo_zero` | 最初的简化 GRPO 目标，不使用 clipping 和 reference KL |
| `grpo_clip_kl` | 组内相对优势、PPO clipping 和 reference KL |
| `eg_grpo` | 熵指导 GRPO，对不同熵区间的 token 使用不同训练权重 |

Countdown 总奖励由答案正确性和格式奖励组成：正确答案贡献 1 分，格式项最多额外贡献 0.1 分。每道题的多条回答在组内进行奖励标准化。

实现细节请参阅 [项目文档](docs/README.md)。

## 环境准备

项目要求 Python 3.11 或更高版本，推荐使用 `uv` 管理依赖：

```bash
uv sync --no-dev --frozen
```

本地训练需要可用的 CUDA 环境。首次运行前，修改 `config_24GB.yaml` 中的模型、数据、checkpoint 和日志路径：

```yaml
model:
  pretrained_model_path: "/path/to/Qwen2.5-3B-Instruct"

data:
  path: "/path/to/Countdown-Tasks-3to4"

training:
  ckpt_dir: "/path/to/checkpoints"
  log_dir: "/path/to/logs"
```

数据集、模型权重、checkpoint、日志、评估响应和 `.env` 均被 `.gitignore` 排除，不会进入 Git。

## 开始训练

### Zero-GRPO 全参数训练

```bash
uv run --no-dev --frozen python train.py \
  --config config_24GB.yaml \
  --loss-type grpo_zero \
  --tuning-method full \
  --max-steps 400
```

### Clipped GRPO + KL + LoRA

```bash
uv run --no-dev --frozen python train.py \
  --config config_24GB.yaml \
  --loss-type grpo_clip_kl \
  --tuning-method lora \
  --lora-rank 32 \
  --max-steps 700
```

### EG-GRPO + LoRA

```bash
uv run --no-dev --frozen python train.py \
  --config config_24GB.yaml \
  --loss-type eg_grpo \
  --tuning-method lora \
  --lora-rank 32 \
  --max-steps 800
```

命令行参数会覆盖 YAML 中的对应配置。不同目标和微调方式会写入不同 checkpoint 子目录，避免实验混淆。

## 恢复训练

从完整状态 checkpoint 继续训练 100 步：

```bash
uv run --no-dev --frozen python train.py \
  --config config_24GB.yaml \
  --resume /path/to/ckpt_000700__grpo_clip_kl__lora-r32.pt \
  --loss-type grpo_clip_kl \
  --tuning-method lora \
  --lora-rank 32 \
  --additional-steps 100
```

新版 checkpoint 可恢复：

- 模型权重或 LoRA adapter；
- AdamW 一阶矩、二阶矩和参数组；
- sampler 的数据顺序和当前位置；
- Python、NumPy、PyTorch CPU 与 CUDA 随机状态；
- 当前 step、配置和运行元数据。

如果日志提示 `weights-only warm start`，说明载入的是旧版权重文件，不是严格意义上的精确恢复。

## 正式评估

下面的命令对 128 道测试题每题采样 8 次：

```bash
uv run --no-dev --frozen python evaluate_checkpoint.py \
  --checkpoint /path/to/checkpoint.pt \
  --config config_24GB.yaml \
  --num-samples 8 \
  --temperature 1.0 \
  --max-gen-len 2048 \
  --question-batch-size 8 \
  --seed 1337 \
  --device cuda:0 \
  --dtype bfloat16 \
  --output-dir eval_results/experiment_name
```

评估输出包括：

- `responses.jsonl`：逐题、逐响应结果；
- `summary.json`：聚合指标；
- 终端摘要：单次采样成功率、`pass@8`、多数投票、奖励、完成率、长度、熵和多样性。

## 当前实验结果

以下结果来自同一批 128 道题，评估条件为 `temperature=1.0`、每题采样 8 次、seed 1337：

| 实验 | 推荐 checkpoint | 单次采样成功率 | pass@8 | 多数投票 | 平均长度 |
|---|---:|---:|---:|---:|---:|
| EG-GRPO | step 800 | 56.05% | 73.44% | 65.63% | 360.94 |
| Clipped GRPO + KL | **step 660** | **59.47%** | **78.13%** | **68.75%** | 479.75 |

当前综合推荐 `grpo_clip_kl` step 660。它的正确率和覆盖率更高，但平均回答比 EG-GRPO step 800 长约 33%。训练在约 500 步后进入平台期，继续使用相同配置长时间训练的收益有限。

这些数字不能直接解释为相对基础模型的净提升：目前缺少基础模型在完全相同协议下的正式评估，而且该测试集已经参与 checkpoint 选择，后续应视为验证集。

完整分析：

- [EG-GRPO 算法](docs/eg_grpo_algorithm.md)
- [EG-GRPO 实验报告](docs/eg_grpo_experiment_report.md)
- [EG-GRPO 复现指南](docs/eg_grpo_reproduction.md)
- [Clipped GRPO + KL 算法](docs/grpo_clip_kl_algorithm.md)
- [Clipped GRPO + KL 实验报告](docs/grpo_clip_kl_experiment_report.md)
- [Clipped GRPO + KL 复现指南](docs/grpo_clip_kl_reproduction.md)

## PyTRIO 后端

PyTRIO 是可选后端。安装额外依赖并使用官方登录配置：

```bash
uv sync --extra pytrio --no-dev --frozen
trio login
```

检查当前账号支持的模型：

```bash
uv run --extra pytrio --no-dev --frozen python train_pytrio.py \
  --config config_pytrio.yaml \
  --list-models
```

开始训练：

```bash
uv run --extra pytrio --no-dev --frozen python train_pytrio.py \
  --config config_pytrio.yaml
```

PyTRIO 训练使用独立的配置、远端 checkpoint URI 和本地运行状态。不要用本地 PyTorch checkpoint 直接替代 PyTRIO 的恢复状态文件。

## 注意事项

- 24GB GPU 的显存峰值通常出现在 rollout 生成阶段；LoRA 只能显著减少训练参数和优化器状态，不能消除 KV cache 与激活占用。
- `pass@8` 使用的推理预算高于单次采样，不应把二者当成同一种部署指标。
- 平均 policy loss 接近 0 不等于停止学习，因为正负组内优势可能在聚合时相互抵消。
- 平均 token entropy 较低不一定代表模型失效，应同时检查高分位熵、答案多样性、全错组比例和独立评估结果。

## License

本项目使用 [Apache License 2.0](LICENSE)。
