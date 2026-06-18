# Reader 错误分析报告

## 总体指标

- 样本数：1843
- EM：0.10255
- normalized_EM：0.113402
- contains_match：0.728703
- 字符级 Precision：0.808424
- 字符级 Recall：0.353961
- 字符级 F1：0.424988
- 平均耗时：0.067688 秒/条

## 错误类型

- long_answer_truncated: 717 条，占比 0.4388, 平均 confidence 0.048282
- possibly_correct_but_em_mismatch: 320 条，占比 0.195838, 平均 confidence 0.099991
- boundary_too_narrow_partial_correct: 202 条，占比 0.123623, 平均 confidence 0.141012
- invalid_or_too_short: 146 条，占比 0.089351, 平均 confidence 0.000233
- semantic_drift_or_wrong: 124 条，占比 0.075887, 平均 confidence 0.051713
- boundary_too_wide_semantically_correct: 76 条，占比 0.046512, 平均 confidence 0.30548
- partial_or_boundary_error: 49 条，占比 0.029988, 平均 confidence 0.083553

## 问题类型分层

- long_explanation: n=614, F1=0.345105, contains=0.693811
- short_answer: n=952, F1=0.461326, contains=0.736345
- other: n=207, F1=0.508298, contains=0.826087
- medical_safety: n=70, F1=0.385104, contains=0.642857

## 答案长度分层

- medium: n=1062, F1=0.318496, contains=0.6742
- long: n=214, F1=0.125156, contains=0.742991
- short: n=567, F1=0.737612, contains=0.825397

## Confidence 分桶

- confidence >= 0.15: n=440, EM=0.370455, F1=0.724411, contains=0.922727
- 0.05 <= confidence < 0.15: n=175, EM=0.074286, F1=0.487445, contains=0.788571
- 0.01 <= confidence < 0.05: n=274, EM=0.025547, F1=0.404365, contains=0.751825
- confidence < 0.01: n=954, EM=0.006289, F1=0.281355, contains=0.621593

## 解释

EM 是严格边界完全匹配指标；中医问答中经常存在边界偏宽、偏窄但语义可接受的情况，因此应同时查看 normalized_EM、contains_match、字符级 F1 和错误类型分布。
Reader 更适合短答案抽取型问题；长解释、总结和医疗建议问题应交给 RAG + LLM 总结。
