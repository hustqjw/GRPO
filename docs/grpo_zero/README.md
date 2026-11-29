# GRPO-Zero 实验报告导航

本目录将 Qwen2.5-3B-Instruct 在 `Countdown-Tasks-3to4` 上的 GRPO-Zero 实验拆分为三个相对独立的部分，避免将实验设置、算法实现和结果解释混在一起。

## 推荐阅读顺序

1. [实验设置与复现指南](reproduction.md)

   介绍模型、Countdown 任务、数据集拆分、训练数据组织和同协议评测方法。

2. [GRPO-Zero 算法与奖励设计](algorithm.md)

   解释当前代码实际执行的组相对策略梯度、奖励函数、组内标准化，以及它与原始 GRPO 目标的差异。

3. [训练结果与分析](results.md)

   给出训练前 Step 0 与训练后 Step 1800、2200、2800 的结果，并分析正确率、采样稳定性、熵、多样性和零方差题组。

## 术语约定

- **Step 0**：未经本项目 GRPO 更新的 Qwen2.5-3B-Instruct，并不意味着该模型没有经过预训练或指令后训练。
- **Step 1800**：完成 1800 个 GRPO-Zero 优化步骤后的 checkpoint。
- **Step 2800**：当前综合推荐的 GRPO-Zero checkpoint。
- **单样本准确率**：全部 1024 条采样回答中正确回答的比例。原评测程序将其记为 `pass_at_1`，本报告使用更不容易误解的名称。
- **`pass@8`**：一道题的 8 条采样回答中至少有 1 条正确的题目比例。

## 报告边界

三篇文档只将已保存的训练配置、源代码、`summary.json` 和 `responses.jsonl` 视为实验证据。与其他目标的横向比较见 [三方法比较](../comparison/three_methods.md)。
