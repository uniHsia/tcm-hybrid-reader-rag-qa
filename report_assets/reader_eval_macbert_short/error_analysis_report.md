# Reader 错误分析报告

## 总体指标

- 样本数：1052
- EM：0.147338
- normalized_EM：0.16635
- contains_match：0.785171
- 字符级 Precision：0.844614
- 字符级 Recall：0.460961
- 字符级 F1：0.519633
- 平均耗时：0.049782 秒/条

## 错误类型

- possibly_correct_but_em_mismatch: 328 条，占比 0.374002, 平均 confidence 0.098745
- boundary_too_narrow_partial_correct: 155 条，占比 0.176739, 平均 confidence 0.123044
- long_answer_truncated: 131 条，占比 0.149373, 平均 confidence 0.060493
- semantic_drift_or_wrong: 91 条，占比 0.103763, 平均 confidence 0.036687
- boundary_too_wide_semantically_correct: 74 条，占比 0.084379, 平均 confidence 0.32278
- invalid_or_too_short: 55 条，占比 0.062714, 平均 confidence 0.000105
- partial_or_boundary_error: 43 条，占比 0.049031, 平均 confidence 0.07412

## 问题类型分层

- short_answer: n=866, F1=0.508426, contains=0.771363
- other: n=186, F1=0.57181, contains=0.849462

## 答案长度分层

- medium: n=604, F1=0.335266, contains=0.708609
- short: n=448, F1=0.768198, contains=0.888393

## Confidence 分桶

- confidence >= 0.15: n=354, EM=0.372881, F1=0.746099, contains=0.940678
- 0.05 <= confidence < 0.15: n=130, EM=0.115385, F1=0.547807, contains=0.861538
- 0.01 <= confidence < 0.05: n=166, EM=0.042169, F1=0.438494, contains=0.76506
- confidence < 0.01: n=402, EM=0.002488, F1=0.344601, contains=0.631841

## 解释

EM 是严格边界完全匹配指标；中医问答中经常存在边界偏宽、偏窄但语义可接受的情况，因此应同时查看 normalized_EM、contains_match、字符级 F1 和错误类型分布。
Reader 更适合短答案抽取型问题；长解释、总结和医疗建议问题应交给 RAG + LLM 总结。
