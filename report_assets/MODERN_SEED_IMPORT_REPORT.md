# 现代中医与公共医疗安全种子库导入报告

## 导入结果

- 原始数据包：`tcm_modern_seed_pack/`，保持不变。
- 现代中医资料：180 条，导入至 `data/raw/modern_tcm/modern_tcm_seed.json`。
- 公共医疗安全资料：30 条，导入至 `data/raw/public_medical/public_medical_safety_seed.json`。
- 合并版 210 条数据未再次导入，避免与两个分类文件重复。
- 重建后文档数：6206 篇。
- 重建后检索片段数：35666 个。

## 格式审计

通过项：

- 三个 JSON 数据文件均可正常解析。
- 分类文件中所有记录均有唯一 `id`、标题、正文、关键词和合法 `source_type`。
- 未发现重复 ID、重复标题或重复正文。
- 所有正文长度均不少于 30 个字符。
- 合并版与两个分类文件合并后的 210 条记录完全一致。

已修正项：

- 将原始 `id` 规范为项目标准字段 `doc_id`。
- 有公开参考链接时，将首个链接写入 `source`，使页面引用可以直接展示真实来源地址。
- 保留 `source_refs`、分类、关键词、安全说明和原始来源标签。
- 增加 `authority_level`、`source_link_status` 和 `review_status`，明确数据审核状态。
- 所有条目均标记为 `needs_expert_review`，不将人工整理内容表述为已完成专业审核。

## 仍需注意的数据质量问题

- 180 条现代中医资料中，97 条附有参考链接，83 条没有逐条参考链接。
- 30 条公共医疗安全资料中，7 条附有参考链接，23 条没有逐条参考链接。
- 共 106 条无逐条来源链接，已标记为 `manual_seed_unverified`。
- 附有链接的记录仍是人工整理或改写内容，标记为 `manual_seed_with_reference`，不代表链接逐字支持全部表述。
- 当前处理与索引链路保留核心字段 `doc_id/title/content/source/source_type`；审核元数据保留在 raw JSON，后续可用于实现权威等级过滤。

## 检索验收

启用 FAISS、BM25 和 GPU BGE reranker 后：

| 问题 | 关键结果 |
|---|---|
| 四君子汤由什么组成？ | Top-1 为 `modern_tcm_0001`，来源类型 `modern_tcm` |
| 我头痛恶心怎么办？ | Top-1 为现代资料；Top-2 为 `public_medical_0002` 安全提醒 |
| 产后恶露不绝怎么办？ | Top-2 为 `public_medical_0026`；Top-3 为 `modern_tcm_0161` |

新增数据已进入 `chunks.json` 与 FAISS metadata：

| source_type | 片段数 |
|---|---:|
| classical_tcm | 29391 |
| teacher_qa | 6065 |
| modern_tcm | 180 |
| public_medical | 30 |

## 后续建议

1. 优先为 106 条无逐条链接记录补充可靠来源。
2. 邀请中医药或医学专业人员复核方剂、证候和安全提醒内容。
3. 后续实现基于 `authority_level` 和 `review_status` 的证据过滤。
4. 对第一人称症状咨询，保证 Top-5 至少包含一条 `public_medical` 安全资料。
