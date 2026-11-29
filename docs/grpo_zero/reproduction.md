# GRPO-Zero 实验设置与复现指南

相关文档：[算法与奖励设计](algorithm.md) · [训练与评估报告](results.md) · [文档索引](../README.md)

## 1. 文档目的

本文档说明模型、任务、数据划分、训练命令和同协议评测方法。

## 2. 使用模型

### 2.1 基础模型

- 模型：[Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)；
- 模型类型：自回归因果语言模型；
- 实验精度：BF16；
- 当前参数更新方式：全参数微调；
- 训练配置：`configs/local_24gb.yaml`。

本报告中的“训练前模型”指尚未经本项目 GRPO-Zero 更新的 Qwen2.5-3B-Instruct。Qwen2.5-3B-Instruct 本身是指令模型，因此“Step 0”不能理解为从随机参数开始训练。

### 2.2 对比的模型状态

| 阶段 | 模型状态 | 权重来源 |
|---|---|---|
| Step 0 | 未经本项目 GRPO 更新 | `/data/qianjiawei/Qwen2.5-3B-Instruct` |
| Step 1800 | 完成 1800 个优化步骤 | `/data/qianjiawei/GRPO/ckpt/ckpt_001800.pt` |
| Step 2200 | 完成 2200 个优化步骤 | `/data/qianjiawei/GRPO/ckpt/ckpt_002200.pt` |
| Step 2800 | 完成 2800 个优化步骤 | `/data/qianjiawei/GRPO/ckpt/ckpt_002800.pt` |

## 3. Countdown 任务定义

### 3.1 输入与输出

每道题包含三个或四个整数，以及一个目标值。模型需要构造一个算术表达式，使表达式的计算结果等于目标值。

任务约束如下：

- 输入中的每个数字必须恰好使用一次；
- 不能使用输入之外的数字；
- 只允许加、减、乘、除和括号；
- 最终算术表达式必须放在 `<answer>...</answer>` 中；
- 推理过程放在 `<think>...</think>` 中。

### 3.2 示例

对于数字 `[1, 2, 3, 4]` 和目标值 `11`，一个合法答案是：

```text
<think>
Use multiplication first and then add the remaining numbers.
</think>
<answer>1 + 2 * 3 + 4</answer>
```

即使表达式的结果等于目标值，只要漏用数字、重复用数字、加入新数字或使用不允许的字符，仍会被判为错误。

### 3.3 实际提示词结构

数据集代码使用系统消息、用户问题和固定回答前缀组成输入。回答前缀为：

```text
Let me solve this step by step.
<think>
```

因为 `<think>` 已经包含在回答前缀中，奖励函数在进行格式检查时会将该标签补回。这是理解格式奖励时必须注意的实现细节。

## 4. 数据集与拆分

### 4.1 数据集

实验使用 [Jiayi-Pan/Countdown-Tasks-3to4](https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4)。数据集原始只提供一个 `train` split，共 490,364 道题。

| 数据范围 | 三数字题 | 四数字题 | 总数 |
|---|---:|---:|---:|
| 原始数据 | 240,632 | 249,732 | 490,364 |
| 训练集 | 240,572 | 249,664 | 490,236 |
| 测试集 | 60 | 68 | 128 |

### 4.2 拆分方式

`CountdownTasksDataset` 按数据文件中的原始顺序取最后 128 条作为测试集，其余 490,236 条作为训练集。

这一拆分方式有两个重要含义：

1. Step 0 和三个训练 checkpoint 可以在完全相同的 128 道题上对比；
2. 这 128 道题不是随机抽样或分层抽样，因此不应将本次数值直接视为一个通用公开基准成绩。

## 5. 训练数据组织

| 项目 | 设置 |
|---|---:|
| 每步问题数 | 32 |
| 每题回答数 | 8 |
| 每步 rollout 总数 | 256 |
| 最大训练生成长度 | 1024 tokens |
| 反向传播 micro batch size | 2 |
| 推荐 checkpoint 步数 | 2800 |
| 学习率 | 1e-5 |
| 权重衰减 | 0 |
| 梯度范数上限 | 1.0 |
| 优化器状态 | CPU offload |

2800 个步骤累计对应 89,600 个问题位置和 716,800 条回答轨迹。“问题位置”不等于去重后的问题数。早期 checkpoint 没有保存优化器、sampler 和 RNG 状态，恢复后只能视为 warm start，而不是完全连续的优化轨迹。

## 6. 同协议评测配置

所有正式结果使用以下共享设置：

| 参数 | 设置 |
|---|---:|
| 测试题数 | 128 |
| 三数字题 | 60 |
| 四数字题 | 68 |
| 每题采样数 | 8 |
| 总回答数 | 1024 |
| 解码方式 | 随机采样 |
| temperature | 1.0 |
| 生成随机种子 | 1337 |
| 最大生成长度 | 2048 tokens |
| 问题 batch size | 16 |
| 每批采样序列数 | 128 |
| 推理精度 | BF16 |

四次评测还共享相同的 prompt、tokenizer、答案解析方式、格式奖励和正确性验证器。

## 7. 训练命令

```bash
uv run --no-dev --frozen python train.py \
  --config configs/local_24gb.yaml \
  --loss-type grpo_zero \
  --tuning-method full \
  --max-steps 2800
```

旧版 step 2800 checkpoint 是 weights-only 文件；若从它继续，只能使用 warm start。新版完整 checkpoint 才支持恢复优化器、数据顺序和 RNG。

## 8. 评估命令

```bash
uv run --no-dev --frozen python evaluate_checkpoint.py \
  --checkpoint /data/qianjiawei/GRPO/ckpt/ckpt_002800.pt \
  --config configs/local_24gb.yaml \
  --num-samples 8 \
  --temperature 1.0 \
  --max-gen-len 2048 \
  --question-batch-size 16 \
  --seed 1337 \
  --device cuda:0 \
  --dtype bfloat16 \
  --output-dir eval_results/grpo_zero_step2800_sample8_t1_seed1337
```

核验后的正式输出已归档到 [results/evaluations/grpo_zero](../../results/evaluations/grpo_zero)。
