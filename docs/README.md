# GRPO 项目文档

本目录记录 Countdown 3–4 数字任务上的三种训练目标。每种方法分别提供算法、结果和复现文档；正式评估原始文件保存在 [`results/evaluations`](../results/evaluations)。

## 方法文档

### GRPO-Zero

- [方法导航](grpo_zero/README.md)
- [算法与奖励](grpo_zero/algorithm.md)
- [训练结果](grpo_zero/results.md)
- [复现指南](grpo_zero/reproduction.md)

### Clipped GRPO + KL

- [算法与项目实现](grpo_clip_kl/algorithm.md)
- [训练结果](grpo_clip_kl/results.md)
- [复现指南](grpo_clip_kl/reproduction.md)

### EG-GRPO

- [算法与项目实现](eg_grpo/algorithm.md)
- [训练结果](eg_grpo/results.md)
- [复现指南](eg_grpo/reproduction.md)

## 横向比较

- [三种方法同协议比较](comparison/three_methods.md)

## 当前结果快照

所有正式指标均来自相同 128 道题，使用 `temperature=1.0`、每题采样 8 次、最大生成长度 2048 和 seed 1337。

| 方法 | 推荐 checkpoint | 微调方式 | 单样本准确率 | `pass@8` | 多数投票 |
|---|---:|---|---:|---:|---:|
| **GRPO-Zero** | step 2800 | 全参数 | **69.92%** | **78.13%** | **75.00%** |
| Clipped GRPO + KL | step 660 | LoRA | 59.47% | **78.13%** | 68.75% |
| EG-GRPO | step 800 | LoRA | 56.05% | 73.44% | 65.63% |

GRPO-Zero step 2800 的总体结果最好，但它使用全参数微调和更多训练步数，因此不能把差距完全归因于损失函数。Clip+KL 在 LoRA 条件下取得与 GRPO-Zero 相同的 `pass@8`，同时保留更高答案多样性。

## 解释边界

- 这 128 道题已经参与 checkpoint 选择，后续应视为验证集；
- 三种方法的微调规模和训练步数不同，不是严格控制变量实验；
- `pass@8`、多数投票和单次采样具有不同推理预算；
- 临时输出仍写入被忽略的 `eval_results/`，只有核验后的正式结果进入 `results/evaluations/`。
