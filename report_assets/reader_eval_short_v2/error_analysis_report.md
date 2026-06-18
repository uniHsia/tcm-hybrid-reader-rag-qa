# Reader 错误分析报告

## 总体指标

- 样本数：1052
- EM：0.151141
- normalized_EM：0.16635
- contains_match：0.768061
- 字符级 Precision：0.826445
- 字符级 Recall：0.44914
- 字符级 F1：0.50875
- 平均耗时：0.063154 秒/条

## 错误类型

- possibly_correct_but_em_mismatch: 328 条，占比 0.374002, 平均 confidence 0.089449
- long_answer_truncated: 141 条，占比 0.160775, 平均 confidence 0.064823
- boundary_too_narrow_partial_correct: 140 条，占比 0.159635, 平均 confidence 0.151823
- semantic_drift_or_wrong: 123 条，占比 0.140251, 平均 confidence 0.05523
- boundary_too_wide_semantically_correct: 69 条，占比 0.078677, 平均 confidence 0.256212
- partial_or_boundary_error: 51 条，占比 0.058153, 平均 confidence 0.064092
- invalid_or_too_short: 25 条，占比 0.028506, 平均 confidence 0.000276

## 问题类型分层

- short_answer: n=866, F1=0.500377, contains=0.749423
- other: n=186, F1=0.547733, contains=0.854839

## 答案长度分层

- medium: n=604, F1=0.331405, contains=0.703642
- short: n=448, F1=0.747849, contains=0.854911

## Confidence 分桶

- confidence >= 0.15: n=325, EM=0.406154, F1=0.745868, contains=0.916923
- 0.05 <= confidence < 0.15: n=147, EM=0.102041, F1=0.550401, contains=0.829932
- 0.01 <= confidence < 0.05: n=192, EM=0.026042, F1=0.426064, contains=0.729167
- confidence < 0.01: n=388, EM=0.018041, F1=0.33527, contains=0.639175

## 解释

EM 是严格边界完全匹配指标；中医问答中经常存在边界偏宽、偏窄但语义可接受的情况，因此应同时查看 normalized_EM、contains_match、字符级 F1 和错误类型分布。
Reader 更适合短答案抽取型问题；长解释、总结和医疗建议问题应交给 RAG + LLM 总结。
