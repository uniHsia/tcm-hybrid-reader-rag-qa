# Reader 错误分析报告

## 总体指标

- 样本数：1052
- EM：0.153042
- normalized_EM：0.170152
- contains_match：0.750951
- 字符级 Precision：0.811479
- 字符级 Recall：0.442075
- 字符级 F1：0.504675
- 平均耗时：0.077622 秒/条

## 错误类型

- possibly_correct_but_em_mismatch: 315 条，占比 0.360825, 平均 confidence 0.100838
- boundary_too_narrow_partial_correct: 135 条，占比 0.154639, 平均 confidence 0.148419
- long_answer_truncated: 133 条，占比 0.152348, 平均 confidence 0.065835
- semantic_drift_or_wrong: 115 条，占比 0.13173, 平均 confidence 0.054894
- boundary_too_wide_semantically_correct: 66 条，占比 0.075601, 平均 confidence 0.306196
- invalid_or_too_short: 63 条，占比 0.072165, 平均 confidence 0.000215
- partial_or_boundary_error: 46 条，占比 0.052692, 平均 confidence 0.085279

## 问题类型分层

- short_answer: n=866, F1=0.494464, contains=0.732102
- other: n=186, F1=0.552213, contains=0.83871

## 答案长度分层

- medium: n=604, F1=0.320257, contains=0.680464
- short: n=448, F1=0.753309, contains=0.845982

## Confidence 分桶

- confidence >= 0.15: n=344, EM=0.412791, F1=0.76351, contains=0.930233
- 0.05 <= confidence < 0.15: n=116, EM=0.094828, F1=0.536594, contains=0.793103
- 0.01 <= confidence < 0.05: n=169, EM=0.017751, F1=0.429937, contains=0.745562
- confidence < 0.01: n=423, EM=0.01182, F1=0.315286, contains=0.595745

## 解释

EM 是严格边界完全匹配指标；中医问答中经常存在边界偏宽、偏窄但语义可接受的情况，因此应同时查看 normalized_EM、contains_match、字符级 F1 和错误类型分布。
Reader 更适合短答案抽取型问题；长解释、总结和医疗建议问题应交给 RAG + LLM 总结。
