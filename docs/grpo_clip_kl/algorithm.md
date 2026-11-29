# Clipped GRPO + KL 算法与项目实现

相关文档：[训练与评估报告](results.md) · [实验复现指南](reproduction.md) · [文档索引](../README.md)

## 1. 文档范围

本文描述本项目中的 `grpo_clip_kl` 训练目标：在 `Qwen2.5-3B-Instruct` 上注入 LoRA，使用组内相对奖励、PPO 风格 clipped surrogate 和 reference KL 完成 Countdown 3–4 数字任务训练。

主要实现位置如下：

- 奖励函数：[countdown.py](../../grpo_core/data/countdown.py)
- rollout、组内标准化和策略更新：[grpo.py](../../grpo_core/training/grpo.py)
- clipped surrogate 与 KL 估计：[objectives.py](../../grpo_core/training/objectives.py)
- LoRA 注入与 adapter 状态：[lora.py](../../grpo_core/training/lora.py)
- checkpoint 与精确恢复：[checkpointing.py](../../grpo_core/training/checkpointing.py)
- 训练入口和参数覆盖：[train.py](../../grpo_core/cli/train.py)
- 本次实验基础配置：[local_24gb.yaml](../../configs/local_24gb.yaml)

## 2. 端到端训练流程

当前配置每个训练 step 选择 32 道题，每道题采样 8 条回答，共形成 256 个 episode：

```text
32 道问题
  → 每题采样 8 条回答
  → 计算答案奖励和格式奖励
  → 在每道题内部标准化奖励
  → 保存 rollout policy 的 chosen-token log probability
  → 计算新旧策略概率比
  → PPO clipped surrogate
  → 加入相对 LoRA 基座的 KL 正则
  → 更新 LoRA 参数
  → 定期保存完整训练状态
```

每道题的 8 条回答构成独立 group。不同题目的绝对奖励不直接比较，梯度主要来自同一道题内回答质量的相对差异。

## 3. 奖励设计

### 3.1 总奖励

当前总奖励为：

$$
R = R_{\mathrm{answer}} + 0.1R_{\mathrm{format}}
$$

答案正确性是主要目标，完整格式最多贡献 0.1。

### 3.2 答案奖励

`answer_reward_function` 从 `<answer>...</answer>` 中提取表达式，并检查：

1. 只包含数字、空格、括号和四则运算符；
2. 输入数字全部且仅使用一次，重复数字按出现次数匹配；
3. 表达式可以执行，并且结果与目标值的误差小于 `1e-5`。

全部满足时，$R_{\mathrm{answer}}=1$；否则为 0。

### 3.3 格式奖励

完整的 `<think>...</think>` 与 `<answer>...</answer>` 格式得到 1 分。不完整格式采用部分奖励：包含 think 区域增加 0.1，包含 answer 区域增加 0.5。进入总奖励后，格式项还会乘 0.1。

训练 prompt 已提供 `<think>` 起始标记，奖励函数在检查格式时会补回该标记。

### 3.4 奖励设计边界

当前奖励没有显式包含：

- 回答长度惩罚；
- 重复 n-gram 惩罚；
- 未生成 EOS 的独立惩罚；
- 推理过程是否简洁或系统化。

因此，两个都答错的响应可能只因格式差异获得不同的小额奖励。如果同组 8 条回答的总奖励完全相同，组内标准化后就没有相对任务优势。

## 4. 组内标准化优势

对于同一道题的回答组 $G$，项目使用：

$$
A_i = \frac{R_i-\mu_G}{\sigma_G+\epsilon}
$$

其中 $\epsilon=10^{-4}$。优势为正的回答应提高其生成 token 的概率，优势为负的回答应降低其概率。

当组内奖励完全相同，所有 $A_i$ 都为 0，此时该题不能提供相对奖励梯度。训练日志中的相关指标为：

- `groups/informative_rate`：组内总奖励存在差异的题目比例；
- `groups/all_correct_rate`：8 条回答全部答对的比例；
- `groups/all_wrong_rate`：8 条回答全部答错的比例。

## 5. PPO clipped surrogate

对生成位置 $t$，当前策略与 rollout policy 的 chosen-token 概率比为：

$$
r_{i,t}(\theta) = \exp{\left(\log{\pi_{\theta}(y_{i,t})}-\log{\pi_{\mathrm{old}}(y_{i,t})}\right)}
$$

本次实验使用 `clip_epsilon=0.2`：

$$
\widetilde{r}_{i,t}(\theta) = \operatorname{clip}{\left(r_{i,t}(\theta),0.8,1.2\right)}
$$

token surrogate 为：

$$
S_{i,t}(\theta)=\min{\left(r_{i,t}(\theta)A_i,\widetilde{r}_{i,t}(\theta)A_i\right)}
$$

每条响应的 policy loss 对有效响应 token 求均值：

$$
\mathcal{L}_{i}^{\mathrm{policy}}=-\frac{\sum_t m_{i,t}S_{i,t}(\theta)}{\sum_t m_{i,t}}
$$

clip 的作用是限制单次更新后新策略相对 rollout policy 的变化。当前实验后期 `clip_fraction` 约为 0.1%，说明绝大多数 token 的 ratio 都在 0.8–1.2 内，更新非常保守，clip 并不是主要瓶颈。

## 6. Reference KL

项目使用非负 sampled-token reverse-KL 估计。记当前策略 chosen-token log probability 为 $\ell_{i,t}$，reference 为 $\ell_{i,t}^{\mathrm{ref}}$，则：

$$
D_{i,t}=\exp{\left(\ell_{i,t}^{\mathrm{ref}}-\ell_{i,t}\right)}-\left(\ell_{i,t}^{\mathrm{ref}}-\ell_{i,t}\right)-1
$$

每条响应的总损失为：

$$
\mathcal{L}_i=\mathcal{L}_{i}^{\mathrm{policy}}+\beta\overline{D_i},\qquad \beta=0.01
$$

本次 LoRA 实验的 reference mode 是 `lora_base`。计算 reference log probability 时临时关闭所有 LoRA adapter，因此无需在显存中常驻第二份完整模型。

后期 policy loss 经常接近 0，是因为组内标准化后的正负优势在记录均值时相互抵消，不代表梯度为 0。训练是否仍在更新应结合 `grad_norm`、KL、reward 和正式评估判断。

## 7. Policy epochs 与统计

`grpo_clip_kl` 使用配置中的 `policy_epochs=2`。第一次 epoch 的当前策略与 rollout policy 接近，第二次 epoch 才更容易产生非 1 的 ratio 和 clip。日志中的：

- `policy_loss`：按 episode 平均的有符号 surrogate loss；
- `kl`：按 episode 和响应 token 平均的 sampled KL；
- `clip_fraction`：超出 clip 区间的有效响应 token 比例；
- `loss`：policy loss 加 `0.01 × KL`。

因为 policy loss 数值可正可负，不能把 total loss 是否单调下降当作模型能力指标。

## 8. LoRA 设计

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

目标模块包括 attention 的 `q_proj`、`k_proj`、`v_proj`、`o_proj`，以及 MLP 的 `gate_proj`、`up_proj`、`down_proj`。基础层全部冻结，只更新 LoRA 低秩矩阵。

## 9. Checkpoint 与精确恢复

新版 LoRA checkpoint 保存：

- LoRA adapter 权重；
- AdamW 一阶矩和二阶矩；
- sampler 排列与当前位置；
- Python、NumPy、PyTorch CPU 和 CUDA RNG；
- 当前 step、下一 step和完整配置；
- run 目录、reference mode 与 LoRA 元数据。

因此新版 checkpoint 可以精确恢复优化轨迹。旧版仅权重 checkpoint 缺少优化器、数据顺序和随机状态，只能 warm start。

## 10. 当前设计的解释

正式结果显示 clipped GRPO 相比 EG-GRPO 获得了更高的单次采样、`pass@8` 和多数投票准确率，但回答更长、答案多样性更高。当前设置更像通过稳定的策略更新保留较宽的搜索分布，而不是把策略快速压缩到少数确定路径。

训练约 500 步后进入平台期：KL 和梯度保持稳定，clip 很少触发，组内全错比例继续缓慢下降，但正式 checkpoint 之间的差异已经很小。后续改进应优先处理四数字困难题、奖励结构和数据分布，而不是仅增加训练步数。

## 11. 原始参考资料

- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300)：提出 GRPO，并将其用于数学推理强化学习。
- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)：PPO 与 clipped surrogate 的原始论文。

这些论文用于说明算法来源；本项目的确切损失、奖励和统计口径以第 1 节列出的本地实现为准。
