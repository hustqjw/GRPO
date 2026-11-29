# GRPO 数学推理训练项目

这是一个面向 Countdown 3–4 数字任务的 GRPO 训练项目，基于自定义 Qwen2 实现，支持三种策略目标、全参数或 LoRA 微调、完整 checkpoint 恢复、本地 GPU 与 PyTRIO 后端，以及多样本正式评估。

## 项目结构

```text
.
├── configs/                    # 本地、24GB GPU 与 PyTRIO 配置
├── grpo_core/
│   ├── backends/               # PyTRIO 后端
│   ├── cli/                    # 训练和评估入口实现
│   ├── data/                   # Countdown 数据、prompt、奖励和数据类型
│   ├── models/                 # Qwen2 与 tokenizer
│   └── training/               # GRPO、目标函数、LoRA、优化器和 checkpoint
├── train.py                    # 本地训练兼容入口
├── train_pytrio.py             # PyTRIO 训练兼容入口
├── evaluate_checkpoint.py      # checkpoint 评估兼容入口
├── docs/                       # 三种方法的算法、结果和复现文档
├── results/evaluations/        # 已核验的正式评估结果
├── examples/                   # 教学示例
├── tests/                      # 单元测试
└── tools/                      # Git 工作树同步工具
```

## 三种训练目标

| 参数值 | 说明 |
|---|---|
| `grpo_zero` | 组内标准化终局奖励和简化策略梯度，不使用概率比 clipping 与 reference KL |
| `grpo_clip_kl` | 组内相对优势、PPO clipped surrogate 和 reference KL |
| `eg_grpo` | 熵指导 GRPO，对低熵与高熵 token 使用不同训练权重 |

Countdown 总奖励由答案正确性和格式奖励组成。正确答案贡献 1 分，格式项最多额外贡献 0.1 分；同一道题的多条回答在组内标准化。

## 环境准备

项目要求 Python 3.11 或更高版本。推荐使用 `uv`：

```bash
uv sync --no-dev --frozen
```

修改 [24GB GPU 配置](configs/local_24gb.yaml) 中的基础模型、数据、checkpoint 和日志路径。数据集、模型、checkpoint、临时日志、`.env` 和虚拟环境不会进入 Git。

## 本地训练

### GRPO-Zero 全参数训练

```bash
uv run --no-dev --frozen python train.py \
  --config configs/local_24gb.yaml \
  --loss-type grpo_zero \
  --tuning-method full \
  --max-steps 2800
```

### Clipped GRPO + KL + LoRA

```bash
uv run --no-dev --frozen python train.py \
  --config configs/local_24gb.yaml \
  --loss-type grpo_clip_kl \
  --tuning-method lora \
  --lora-rank 32 \
  --max-steps 700
```

### EG-GRPO + LoRA

```bash
uv run --no-dev --frozen python train.py \
  --config configs/local_24gb.yaml \
  --loss-type eg_grpo \
  --tuning-method lora \
  --lora-rank 32 \
  --max-steps 800
```

命令行参数会覆盖 YAML 中的对应配置。不同目标和微调方式使用不同 checkpoint 子目录和文件名。

## 恢复训练

```bash
uv run --no-dev --frozen python train.py \
  --config configs/local_24gb.yaml \
  --resume /path/to/checkpoint.pt \
  --loss-type grpo_clip_kl \
  --tuning-method lora \
  --lora-rank 32 \
  --additional-steps 100
```

新版 checkpoint 可恢复模型或 adapter、AdamW 状态、sampler、Python/NumPy/PyTorch RNG、step 和运行配置。旧版 weights-only checkpoint 只能 warm start。

## 正式评估

```bash
uv run --no-dev --frozen python evaluate_checkpoint.py \
  --checkpoint /path/to/checkpoint.pt \
  --config configs/local_24gb.yaml \
  --num-samples 8 \
  --temperature 1.0 \
  --max-gen-len 2048 \
  --question-batch-size 8 \
  --seed 1337 \
  --device cuda:0 \
  --dtype bfloat16 \
  --output-dir eval_results/experiment_name
```

临时评估写入被忽略的 `eval_results/`。确认协议和文件完整后，再将正式结果归档到 [`results/evaluations`](results/evaluations)。

## 当前正式结果

三种方法均在相同 128 道题上使用 `temperature=1.0`、每题采样 8 次、最大生成长度 2048 和 seed 1337：

| 方法 | 推荐 checkpoint | 微调方式 | 单样本准确率 | `pass@8` | 多数投票 |
|---|---:|---|---:|---:|---:|
| **GRPO-Zero** | step 2800 | 全参数 | **69.92%** | **78.13%** | **75.00%** |
| Clipped GRPO + KL | step 660 | LoRA | 59.47% | **78.13%** | 68.75% |
| EG-GRPO | step 800 | LoRA | 56.05% | 73.44% | 65.63% |

GRPO-Zero 当前总体结果最好，但它使用全参数微调和更多训练步数，因此这不是严格控制变量的算法消融。完整解释见 [三方法比较](docs/comparison/three_methods.md)。

## 文档入口

- [文档总览](docs/README.md)
- [GRPO-Zero](docs/grpo_zero/README.md)
- [Clipped GRPO + KL](docs/grpo_clip_kl/results.md)
- [EG-GRPO](docs/eg_grpo/results.md)
- [三方法比较](docs/comparison/three_methods.md)
- [正式结果说明](results/README.md)

## PyTRIO 后端

```bash
uv sync --extra pytrio --no-dev --frozen
trio login

uv run --extra pytrio --no-dev --frozen python train_pytrio.py \
  --config configs/pytrio.yaml \
  --list-models
```

开始训练时去掉 `--list-models`。PyTRIO 使用独立的远端 checkpoint URI 和本地状态文件，不能用本地 PyTorch checkpoint 直接替代。

## 测试

```bash
uv run --no-dev --frozen python -m unittest discover -s tests -v
```

## 开发与运行目录同步

桌面 Git 仓库是源码真源，`L:\LLM\GRPO` 是服务器运行镜像。Git hook 会把当前 `HEAD` 中受跟踪的文件同步到 L 盘，并通过哈希清单删除未被服务器修改的旧路径；数据集、虚拟环境、checkpoint 和日志不会被删除。

## License

本项目使用 [Apache License 2.0](LICENSE)。
