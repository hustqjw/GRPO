# 正式评估结果

本目录只保存经过核验、用于项目报告的正式评估输出。临时运行仍写入根目录下被 Git 忽略的 `eval_results/`。

```text
results/evaluations/
├── grpo_zero/
├── grpo_clip_kl/
└── eg_grpo/
```

每个评估目录通常包含：

- `summary.json`：聚合指标和逐题统计；
- `responses.jsonl`：每条采样响应、奖励与解析结果。

正式横向比较统一使用 128 道题、每题 8 次采样、`temperature=1.0`、最大生成长度 2048 和 seed 1337。历史单次采样结果保留用于审计，但不进入三方法主比较表。

报告入口见 [三方法比较](../docs/comparison/three_methods.md)。
