# EG-GRPO 算法与项目实现

相关文档：[训练与评估报告](results.md) · [实验复现指南](reproduction.md) · [文档索引](../README.md)

## 1. 文档范围

本文只描述本项目当前完成的主实验：在 `Qwen2.5-3B-Instruct` 上注入 LoRA，并使用 EG-GRPO 在 Countdown 3–4 数字任务上训练。本文不比较其他训练目标，也不把尚未运行的实验写成既定结论。

主要实现位置如下：

- 奖励函数：[countdown.py](../../grpo_core/data/countdown.py)
- rollout、组内标准化和策略更新：[grpo.py](../../grpo_core/training/grpo.py)
- EG-GRPO token advantage 与 KL 估计：[objectives.py](../../grpo_core/training/objectives.py)
- LoRA 注入与 adapter 状态：[lora.py](../../grpo_core/training/lora.py)
- checkpoint 与精确恢复：[checkpointing.py](../../grpo_core/training/checkpointing.py)
- 训练入口和参数覆盖：[train.py](../../grpo_core/cli/train.py)
- 本次实验基础配置：[local_24gb.yaml](../../configs/local_24gb.yaml)

## 2. 端到端训练流程

本次配置每个训练 step 选择 32 道题，每题生成 8 条回答，共形成 256 个 episode。训练流程为：

```text
32 道问题
  → 每题采样 8 条回答
  → 计算答案奖励和格式奖励
  → 在每道题的 8 条回答内标准化奖励
  → 计算回答中每个 token 的策略熵
  → 构造 EG-GRPO token advantage
  → 加入相对 LoRA 基座的 KL 正则
  → 更新 LoRA 参数
  → 定期保存完整训练状态
```

由于相对优势是在同一道题的回答组内计算，不同题目的绝对难度不会直接决定梯度大小。真正提供区分信号的是同组回答之间的奖励差异。

## 3. 奖励设计

### 3.1 总奖励

当前总奖励为：

$$
R = R_{\mathrm{answer}} + 0.1R_{\mathrm{format}}
$$

其中答案奖励和格式奖励的取值范围均为 0 到 1，因此正确答案是主要优化目标，完整格式最多贡献 0.1。

### 3.2 答案奖励

`answer_reward_function` 从 `<answer>...</answer>` 中提取表达式，并依次检查：

1. 表达式只包含数字、空格、括号和四则运算符。
2. 输入数字全部且仅使用一次；重复数字按出现次数匹配。
3. 表达式可以执行，并且结果与目标值的误差小于 `1e-5`。

全部满足时，$R_{\mathrm{answer}}=1$；否则为 0。

### 3.3 格式奖励

完整的 `<think>...</think>` 与 `<answer>...</answer>` 格式得到 1 分。不完整格式采用部分奖励：包含 think 区域增加 0.1，包含 answer 区域增加 0.5。进入总奖励后，格式项还会再乘 0.1。

训练 prompt 已经提供 `<think>` 起始标记，因此奖励函数在检查格式前会把该标记补回响应开头。

### 3.4 当前奖励没有覆盖的因素

当前奖励没有显式加入以下项目：

- 回答长度惩罚；
- 重复 n-gram 惩罚；
- 未生成 EOS 的独立惩罚；
- 推理步骤是否简洁或是否覆盖了系统化搜索。

这意味着两个都没有正确答案的响应，可能只因格式差异获得不同的小额奖励；如果同组 8 条回答的总奖励完全相同，组内标准化后就没有任务奖励方向上的相对优势。

## 4. GRPO 组内优势

对同一道题的回答组 $G$，项目使用组内均值和标准差标准化原始奖励：

$$
A_i = \frac{R_i-\mu_G}{\sigma_G+\epsilon}
$$

代码中的 $\epsilon$ 为 `1e-4`。标准化后的 $A_i$ 同时包含答案奖励和格式奖励带来的差异。

当组内奖励完全相同时，所有回答的 $A_i$ 都为 0。此时普通的组内相对奖励不能指出哪条回答更好；EG-GRPO 仍可能通过高熵 token bonus 提供探索信号，但该信号不等价于任务正确性监督。

训练日志中的组指标含义为：

- `groups/informative_rate`：组内总奖励存在差异的题目比例；
- `groups/all_correct_rate`：组内 8 条回答全部答对的比例；
- `groups/all_wrong_rate`：组内 8 条回答全部答错的比例。

## 5. Token entropy

对第 $i$ 条回答的第 $t$ 个生成位置，词表分布的熵为：

$$
H_{i,t} = -\sum_{v\in\mathcal{V}}p_{i,t}(v)\log{p_{i,t}(v)}
$$

EG-GRPO 使用词表大小进行归一化：

$$
h_{i,t} = \frac{H_{i,t}}{\log{|\mathcal{V}|}}
$$

$h_{i,t}$ 越大，表示模型在该位置的候选 token 之间越不确定。熵描述的是局部生成分布，不直接代表整道数学题是否正确。

训练日志中的 `entropy` 是所有有效响应 token 的平均熵；`entropy/p50`、`entropy/p80` 和 `entropy/p95` 则用于观察分布，而不是只看一个均值。

## 6. 熵引导 token advantage

本次实验使用以下参数：

| 参数 | 数值 | 作用 |
|---|---:|---|
| `low_fraction` | 0.2 | 每条响应中最低熵 20% token 不接收序列奖励优势 |
| `high_fraction` | 0.5 | 每条响应中最高熵 50% token 接收熵引导 bonus |
| `kappa` | 1.0 | 控制从低熵区域转移到高熵区域的 bonus 规模 |

对每条响应，代码按归一化熵从小到大排序，构造两个 mask：

- $m_{i,t}^{\mathrm{reward}}$：最低熵 20% token 为 0，其余为 1；
- $m_{i,t}^{\mathrm{high}}$：最高熵 50% token 为 1，其余为 0。

熵引导后的 token advantage 为：

$$
A_{i,t}^{\mathrm{EG}} = m_{i,t}^{\mathrm{reward}}A_i + m_{i,t}^{\mathrm{high}}h_{i,t}\alpha_{\mathrm{EG}}
$$

$\alpha_{\mathrm{EG}}$ 由当前训练 batch 中被移除的低熵优势质量和高熵区域的熵质量共同决定：

$$
\alpha_{\mathrm{EG}} = \kappa\frac{M_{\mathrm{low}}}{M_{\mathrm{high}}}
$$

这种设计把一部分更新重点从低熵、较确定的 token 转移到高熵决策位置。其目标是增加对关键分支的探索，而不是简单地提高整条回答的全局熵。

## 7. Policy loss 与 KL 正则

EG-GRPO 分支按响应长度归一化 token policy loss：

$$
\mathcal{L}_{i}^{\mathrm{policy}} = -\frac{\sum_t m_{i,t}\log{\pi_{\theta}(y_{i,t}\mid x_i,y_{i,<t})}A_{i,t}^{\mathrm{EG}}}{\sum_t m_{i,t}}
$$

项目还对当前策略与 reference policy 计算非负的 sampled-token reverse-KL 估计，并使用 `kl_beta=0.01` 加到总损失：

$$
\mathcal{L}_i = \mathcal{L}_{i}^{\mathrm{policy}} + \beta\overline{D_i},\qquad \beta=0.01
$$

本次 LoRA 实验的 reference mode 是 `lora_base`。计算 reference log-probability 时临时关闭所有 LoRA adapter，因此 reference 是未加 adapter 更新的基础模型，而不是另一份常驻显存的完整模型。

需要注意，当前代码只对 clipped GRPO 使用配置中的多轮 `policy_epochs`。EG-GRPO 每个 rollout batch 实际只进行 1 个 policy epoch，且不使用 PPO clip，所以训练日志中的 `clip_fraction` 始终为 0。

## 8. LoRA 设计

本次实验 LoRA 参数如下：

| 参数 | 数值 |
|---|---:|
| rank | 32 |
| alpha | 64 |
| scaling | 2.0 |
| dropout | 0 |
| 注入模块数 | 252 |
| 可训练参数 | 59,867,136 |
| 总参数 | 3,145,805,824 |
| 可训练比例 | 1.903% |

目标模块包括 attention 的 `q_proj`、`k_proj`、`v_proj`、`o_proj`，以及 MLP 的 `gate_proj`、`up_proj`、`down_proj`。基础线性层被冻结，只更新 LoRA 的低秩矩阵。

## 9. Checkpoint 与精确恢复

当前 checkpoint format version 为 2。LoRA checkpoint 保存：

- LoRA adapter 权重；
- 优化器完整状态，包括一阶矩和二阶矩；
- sampler 的排列与当前位置；
- Python、NumPy、PyTorch CPU 和 CUDA RNG 状态；
- 当前 step、下一 step、完整配置；
- run 目录、训练目标、reference mode 和 LoRA 元数据。

因此新版 checkpoint 可以精确恢复优化轨迹。旧版仅权重 checkpoint 缺少优化器、数据顺序和随机状态，只能作为 warm start，不能视为严格 resume。

## 10. 设计边界

EG-GRPO 在本项目中的作用是把训练信号集中到不确定的生成决策，但它没有显式搜索数学表达式，也没有保证四数字组合的覆盖率。训练结果显示，模型已经较好掌握三数字题，而四数字题仍是主要误差来源。这说明下一步若要继续改进，应同时考虑数据难度分布、奖励塑形和困难题监督，而不能只依赖增加训练步数或提高熵。
