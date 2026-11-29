# GRPO-Zero 算法与奖励设计

相关文档：[训练与评估报告](results.md) · [实验复现指南](reproduction.md) · [文档索引](../README.md)

## 1. 文档目的

本文档以当前 `grpo_zero` 训练分支为准，解释项目实际执行的策略更新，并将它与 [DeepSeekMath](https://arxiv.org/abs/2402.03300) 中的原始 GRPO 目标区分开。核心实现位于 [grpo.py](../../grpo_core/training/grpo.py) 和 [countdown.py](../../grpo_core/data/countdown.py)。

本文档中需要严格区分三类内容：

1. **已实现**：当前代码确实执行的计算；
2. **原始 GRPO**：论文完整目标包含、但当前项目没有实现的部分；
3. **其他目标**：同一项目中的 `grpo_clip_kl` 和 `eg_grpo` 已实现其他更新方式，但不属于本页描述的 `grpo_zero` 损失。

## 2. 算法总览

每个训练步骤的数据流程如下：

```text
采样32道问题
    ↓
每题生成8条回答，共256条rollout
    ↓
分别计算答案奖励和格式奖励
    ↓
在同一道题的8条回答内标准化奖励
    ↓
将每条回答的标准化奖励分配给该回答的所有生成token
    ↓
计算加权token log probability损失
    ↓
累积所有micro batch梯度
    ↓
梯度范数裁剪，执行一次optimizer.step()
```

该实现使用组内相对奖励代替价值模型，不需要额外训练 critic。但它也删去了原始 GRPO 中的旧策略概率比、PPO clip 和参考策略 KL。

## 3. 奖励设计

### 3.1 总奖励

对第 $i$ 条回答，总奖励为：

$$
R_i
=
R_{\mathrm{answer},i}
+
0.1R_{\mathrm{format},i}.
$$

其中：

- $R_{\mathrm{answer},i}$ 是答案正确性奖励；
- $R_{\mathrm{format},i}$ 是格式奖励；
- 单条回答的最高总奖励是 $1.1$。

### 3.2 答案奖励

答案奖励只有两个取值：

- 算术表达式合法且结果正确：$R_{\mathrm{answer},i}=1$；
- 其他情况：$R_{\mathrm{answer},i}=0$。

正确性验证器依次检查：

1. 是否包含 `<answer>...</answer>`；
2. 答案内容是否非空；
3. 是否只包含数字、四则运算符、括号和空格；
4. 是否恰好使用了所有输入数字；
5. 表达式结果是否等于目标值。

该奖励是可验证的确定性奖励，不需要奖励模型或 LLM-as-a-Judge。

### 3.3 格式奖励

格式奖励的原始值为：

- 完整匹配 `<think>...</think>\n<answer>...</answer>`：$1.0$；
- 仅检测到 `<think>...</think>`：增加 $0.1$；
- 仅检测到 `<answer>...</answer>`：增加 $0.5$；
- 两者都不存在：$0$。

格式奖励进入总奖励时再乘以 $0.1$，因此答案正确性是主导信号，格式只提供较弱的辅助信号。

## 4. 组内奖励标准化

### 4.1 分组

同一个 prompt 生成的 $G=8$ 条回答属于同一个奖励组。对第 $g$ 道题，组内平均奖励为：

$$
\bar{R}_g
=
\frac{1}{G}
\sum_{j=1}^{G}
R_{g,j}.
$$

组内标准差为：

$$
\sigma_g
=
\sqrt{
\frac{1}{G}
\sum_{j=1}^{G}
\left(R_{g,j}-\bar{R}_g\right)^2
}.
$$

### 4.2 相对优势

当前代码使用以下标准化奖励作为整条回答的优势：

$$
\hat{A}_{g,i}
=
\frac{
R_{g,i}-\bar{R}_g
}{
\sigma_g+10^{-4}
}.
$$

该优势会被应用到回答 $i$ 的所有生成 token，而不会为不同 token 分别计算过程奖励。

### 4.3 优势的直观含义

- 奖励高于同组平均值的回答获得正优势，其 token 概率会被提高；
- 奖励低于同组平均值的回答获得负优势，其 token 概率会被降低；
- 如果同组回答奖励完全相同，所有优势都为零。

因此，全对组和奖励完全相同的全错组都不能给当前策略梯度提供有效的组内学习信号。

## 5. 当前策略损失

### 5.1 Token 级目标

设 $m_{g,i,t}$ 是生成 token 的布尔 mask，$N_{\mathrm{token}}$ 是所有有效生成 token 数。当前代码实际优化的目标可写为：

$$
\mathcal{L}_{\mathrm{current}}
=
-\frac{1}{N_{\mathrm{token}}}
\sum_{g,i,t}
m_{g,i,t}
\hat{A}_{g,i}
\log{\left(
\pi_{\theta}
y_{g,i,t}
\mid
x_g,y_{g,i,<t}
\right)}.
$$

这一实现具有以下特征：

- 只对模型生成的 token 计算损失，prompt token 被 mask；
- 同一条回答的所有 token 共享同一个优势；
- 所有 token 在全批范围内按 token 总数归一化；
- 回答越长，参与求和的 token 越多，因此该实现不是对每条回答先独立做长度平均。

### 5.2 Micro batch 和优化器步骤

256 条 rollout 按序列长度排序，再以 `micro_batch_size=2` 计算梯度。所有 micro batch 的梯度累积完成后，代码才会：

1. 将梯度范数裁剪到最大 $1.0$；
2. 执行一次 `optimizer.step()`；
3. 清空梯度。

因此，当前每批 rollout 只会产生一次参数更新。

## 6. 与原始 GRPO 目标的差异

### 6.1 旧策略概率比

原始 GRPO 对比当前策略与生成 rollout 的旧策略。对某个 token，概率比可写为：

$$
r_{g,i,t}(\theta)
=
\frac{
\pi_{\theta}
\left(y_{g,i,t}\mid x_g,y_{g,i,<t}\right)
}{
\pi_{\theta_{\mathrm{old}}}
\left(y_{g,i,t}\mid x_g,y_{g,i,<t}\right)
}.
$$

`grpo_zero` 分支没有保存 rollout 时的旧 log probability，也没有计算 $r_{g,i,t}$。

### 6.2 PPO clip

原始 PPO 和原始 GRPO 使用裁剪概率比限制策略一次移动过远。其核心项可表示为：

$$
\min{\left(
r_{g,i,t}\hat{A}_{g,i},
\mathrm{clip}
\left(r_{g,i,t},1-\epsilon,1+\epsilon\right)
\hat{A}_{g,i}
\right)}.
$$

当前代码中的 `torch.nn.utils.clip_grad_norm_` 是**梯度范数裁剪**，而不是 PPO 的**概率比裁剪**。两者作用对象和数学含义都不同。[PPO 原始论文](https://arxiv.org/abs/1707.06347) 将 clipped surrogate objective 用于限制过大的策略更新。

如果只在当前代码中写入 clip 公式，但仍然在所有梯度计算完成后只更新一次，则当前策略与旧策略的比率在计算期间基本为 $1$，clip 很难产生实际作用。要让 clip 真正生效，需要保存旧 log probability，并在同一批 rollout 上执行多轮策略更新或多次优化器步骤。

### 6.3 参考策略 KL

原始 GRPO 目标还包含当前策略与参考策略之间的 KL 惩罚。它的作用是限制当前模型过度偏离初始模型。

`grpo_zero` 分支：

- 没有加载冻结的参考模型；
- 没有计算参考策略 log probability；
- 没有 KL 惩罚系数；
- 损失中没有 KL 项。

### 6.4 实现定位

基于以上差异，`grpo_zero` 更准确的技术描述是：

> 使用组内标准化终局奖励的 on-policy 策略梯度，或者简化的 GRPO-Zero。

它保留了 GRPO 的“组相对优势”核心思想，但不是 DeepSeekMath 论文中完整的 GRPO 优化目标。
