# Reader 错误分析报告

## 总体指标

- 样本数：1052
- EM：0.145437
- normalized_EM：0.164449
- contains_match：0.802281
- 字符级 Precision：0.836573
- 字符级 Recall：0.463962
- 字符级 F1：0.521213
- 平均耗时：0.047185 秒/条

## 错误类型

- possibly_correct_but_em_mismatch: 340 条，占比 0.386803, 平均 confidence 0.080881
- boundary_too_narrow_partial_correct: 152 条，占比 0.172924, 平均 confidence 0.105766
- long_answer_truncated: 142 条，占比 0.161547, 平均 confidence 0.060264
- semantic_drift_or_wrong: 109 条，占比 0.124005, 平均 confidence 0.030874
- boundary_too_wide_semantically_correct: 80 条，占比 0.091013, 平均 confidence 0.283332
- partial_or_boundary_error: 46 条，占比 0.052332, 平均 confidence 0.063026
- invalid_or_too_short: 10 条，占比 0.011377, 平均 confidence 9.1e-05

## 问题类型分层

- short_answer: n=866, F1=0.512066, contains=0.789838
- other: n=186, F1=0.563802, contains=0.860215

## 答案长度分层

- medium: n=604, F1=0.34724, contains=0.75
- short: n=448, F1=0.755765, contains=0.872768

## Confidence 分桶

- confidence >= 0.15: n=339, EM=0.368732, F1=0.734924, contains=0.932153
- 0.05 <= confidence < 0.15: n=154, EM=0.116883, F1=0.540218, contains=0.876623
- 0.01 <= confidence < 0.05: n=209, EM=0.033493, F1=0.435428, contains=0.755981
- confidence < 0.01: n=350, EM=0.008571, F1=0.357083, contains=0.671429

## 解释

EM 是严格边界完全匹配指标；中医问答中经常存在边界偏宽、偏窄但语义可接受的情况，因此应同时查看 normalized_EM、contains_match、字符级 F1 和错误类型分布。
Reader 更适合短答案抽取型问题；长解释、总结和医疗建议问题应交给 RAG + LLM 总结。
