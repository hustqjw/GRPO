# GRPO 项目文档

本目录记录 Countdown 3–4 数字任务上的两条 LoRA 强化学习实验线。训练代码支持多种目标，但这里仅汇总已经完成正式评估的 EG-GRPO 与 clipped GRPO。

## 文档导航

### EG-GRPO

- [算法与项目实现](eg_grpo_algorithm.md)
- [训练与评估报告](eg_grpo_experiment_report.md)
- [实验复现指南](eg_grpo_reproduction.md)

### Clipped GRPO + KL

- [算法与项目实现](grpo_clip_kl_algorithm.md)
- [训练与评估报告](grpo_clip_kl_experiment_report.md)
- [实验复现指南](grpo_clip_kl_reproduction.md)

## 当前结果快照

所有正式指标均来自同一批 128 道题，使用 `temperature=1.0`、每题采样 8 次和 seed 1337。

| 实验 | 推荐 checkpoint | 单次采样成功率 | pass@8 | 多数投票 | 平均长度 |
|---|---:|---:|---:|---:|---:|
| EG-GRPO | step 800 | 56.05% | 73.44% | 65.63% | 360.94 |
| Clipped GRPO + KL | **step 660** | **59.47%** | **78.13%** | **68.75%** | 479.75 |

当前默认推荐 `grpo_clip_kl` step 660。它在单次采样、`pass@8` 和多数投票上均高于 EG-GRPO step 800，但回答平均长约 33%，推理成本更高。

## 解释边界

- 当前没有基础模型在相同 `num_samples=8` 协议下的正式 baseline，不能量化相对基础模型的净提升。
- 这 128 道题已经用于 checkpoint 选择，后续应视为验证集。
- `pass@8`、多数投票和单次采样具有不同推理预算，不能直接视为同一种部署方式。
- 原始 event、checkpoint、`responses.jsonl` 和 `eval_results/` 不进入 Git；文档只保存聚合结果和可复现命令。
