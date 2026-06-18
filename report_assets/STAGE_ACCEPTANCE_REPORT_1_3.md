# 中医文献智能问答系统阶段验收报告

验收范围：数据源路由、BM25 混合检索、BGE reranker 精排  
验收日期：2026-06-15

## 一、阶段结论

本阶段要求的 1-3 已完成：

1. 所有现有 chunk 和 FAISS metadata 已写入 `source_type`。
2. 用户问题会同时进入 FAISS 和 BM25，各召回 Top-30 并合并去重。
3. `BAAI/bge-reranker-v2-m3` 已下载到项目本地并成功在 CPU 上加载。
4. BGE 加载或推理失败时，系统会自动降级到混合检索综合排序。
5. Streamlit 页面可以选择检索范围，并展示来源类型和各阶段分数。

当前没有实现第 4-6 阶段：真正 LLM 生成、古籍白话解释、三类专项评估集。

## 二、修改文件与功能

| 文件 | 修改内容 |
|---|---|
| `src/source_router.py` | 新增来源类型推断、检索范围映射、第一人称医疗咨询识别和来源路由加权。 |
| `src/bm25_retriever.py` | 新增 Jieba 搜索模式分词、BM25 持久化倒排索引、Top-k 检索和来源范围过滤。 |
| `src/reranker.py` | 新增 BGE Cross-Encoder 延迟加载、真实精排、模型状态和失败自动 fallback。 |
| `src/retriever.py` | 重构为混合检索编排器：FAISS Top-30、BM25 Top-30、合并去重、融合筛选、BGE 精排、最终 Top-5。 |
| `src/config.py` | 新增 BM25、reranker、候选数量、模型路径和下载控制配置；自动发现项目本地 reranker。 |
| `src/data_loader.py` | 加载原始数据时生成或读取 `source_type`。 |
| `src/preprocess.py` | 清洗文档时保留 `source_type`。 |
| `src/splitter.py` | 切块时把 `source_type` 写入每个 chunk。 |
| `src/build_index.py` | FAISS metadata 持久化 `source_type`；Embedding 默认离线优先加载。 |
| `src/pipeline.py` | 支持 `search_scope` 和 `use_reranker` 参数。 |
| `app.py` | 新增“检索范围”和“启用 BGE reranker 精排”；展示来源类型、向量分、BM25 分、最终排序分。 |
| `run_qa.py` | 新增 `--search_scope` 和 `--no_reranker`。 |
| `run_build_index.py` | 构建 FAISS 后同步构建 BM25 索引。 |
| `scripts/backfill_source_types.py` | 为已有 documents、chunks 和 FAISS metadata 补齐 `source_type`。 |
| `tests/test_hybrid_retrieval.py` | 新增 BM25、来源路由、范围过滤和 reranker fallback 测试。 |
| `tests/test_data_processing.py` | 验证 `source_type` 在数据处理链路中保留。 |
| `tests/test_index_retrieval.py` | 验证混合检索结果字段和来源范围。 |
| `tests/test_qa_pipeline.py` | 更新 Pipeline 新检索参数兼容测试。 |
| `README.md` | 增加混合检索、reranker、本地模型和运行说明。 |
| `MODULE_GUIDE.md` | 更新混合检索与 reranker 原理说明。 |
| `requirements.txt` | 增加 reranker tokenizer 依赖 `sentencepiece`。 |

生成或迁移的运行文件：

| 文件/目录 | 说明 |
|---|---|
| `data/processed/documents.json` | 5996 篇文档已补齐 `source_type`。 |
| `data/processed/chunks.json` | 35456 个 chunk 已补齐 `source_type`。 |
| `vector_store/faiss_index/metadata.json` | 35456 条 metadata 已补齐 `source_type`。 |
| `vector_store/faiss_index/bm25_index.pkl` | BM25 持久化索引，约 35.6 MB，412600 个词项。 |
| `models/reranker/bge-reranker-v2-m3/` | 已下载 BGE reranker，权重约 2.27 GB。 |
| `report_assets/hybrid_reranker_top5_results.json` | 5 个问题的完整真实精排结果。 |

## 三、source_type 核验

`chunks.json`：

- 总数：35456
- 包含 `source_type`：35456
- `classical_tcm`：29391
- `teacher_qa`：6065

FAISS `metadata.json`：

- 总数：35456
- 包含 `source_type`：35456
- `classical_tcm`：29391
- `teacher_qa`：6065

当前尚未导入 `modern_tcm` 和 `public_medical` 数据，所以选择“现代资料”时可能没有结果。

## 四、混合检索流程

```text
question
  -> FAISS Top-30
  -> BM25 Top-30
  -> 按 chunk_id 合并去重
  -> 计算 fallback_score 并筛选 Top-30
  -> BGE reranker
  -> 最终 Top-5
```

候选结果已包含：

- `vector_score`
- `bm25_score`
- `source_type`
- `fallback_score`
- `reranker_model_score`
- `rerank_score`

某个候选只被一种检索方式召回时，另一种分数为 `null`，这是正常情况。

## 五、reranker 状态与 fallback

实际加载状态：`ready`

- 模型：`BAAI/bge-reranker-v2-m3`
- 本地路径：`models/reranker/bge-reranker-v2-m3`
- 设备：CPU
- 模型文件：`model.safetensors`，约 2.27 GB

真实精排时：

```text
rerank_score = 0.65 * reranker_model_score + 0.35 * fallback_score
```

这样可以避免 Cross-Encoder 偶发误判完全覆盖 BM25 和 FAISS 的可靠证据。

模型未配置、加载失败、推理失败或用户关闭精排时，系统自动使用：

```text
fallback_score =
  0.42 * normalized_vector_score
  + 0.32 * normalized_bm25_score
  + 0.16 * reciprocal_rank_fusion
  + 0.10 * lexical_overlap
  + source_routing_bonus
```

第一人称医疗咨询在“全部”范围下：

- 优先 `teacher_qa`
- 其次 `modern_tcm` / `public_medical`
- `classical_tcm` 保留为参考，但降低优先级

## 六、页面验收

页面已经支持：

- 检索范围：全部、老师问答数据、古籍原文、现代资料
- BGE reranker 开关
- 向量相似度阈值
- `source_type` 展示
- `vector_score` 展示
- `bm25_score` 展示
- `rerank_score` 展示
- 精排方式展示

Streamlit HTTP 启动检查结果：`HTTP 200`。

## 七、5 个问题真实 Top-5 结果

以下结果使用真实本地 BGE reranker，不是 fallback。完整片段见
`report_assets/hybrid_reranker_top5_results.json`。

### 1. 四君子汤主要治疗什么证候？

检索范围：全部；精排耗时：60.07 秒。

| 排名 | source_type | chunk_id | vector | BM25 | rerank |
|---:|---|---|---:|---:|---:|
| 1 | classical_tcm | `canon-黄帝内经-0057_chunk_0159` | 0.6257 | 20.0105 | 0.8592 |
| 2 | teacher_qa | `688_chunk_0001` | - | 24.4521 | 0.7817 |
| 3 | classical_tcm | `canon-黄帝内经-0057_chunk_0160` | 0.6537 | - | 0.6223 |
| 4 | classical_tcm | `canon-金匮要略-0050_chunk_0010` | 0.6062 | 18.8956 | 0.5033 |
| 5 | teacher_qa | `16979_chunk_0001` | 0.6584 | 24.2505 | 0.4665 |

结论：当前语料缺少明确的“四君子汤主治脾胃气虚证”标准知识片段，Top-1 质量不足。这是数据覆盖坏例，需要补充现代方剂资料。

### 2. 什么类型的胆囊结石可不作治疗？

检索范围：老师问答数据；精排耗时：42.59 秒。

| 排名 | source_type | chunk_id | vector | BM25 | rerank |
|---:|---|---|---:|---:|---:|
| 1 | teacher_qa | `1240_chunk_0001` | 0.7418 | 43.3867 | 0.9514 |
| 2 | teacher_qa | `1228_chunk_0001` | 0.7341 | 36.4717 | 0.5047 |
| 3 | teacher_qa | `1007_chunk_0001` | 0.6614 | 43.3278 | 0.3265 |
| 4 | teacher_qa | `894_chunk_0001` | 0.6765 | 24.1429 | 0.3191 |
| 5 | teacher_qa | `10941_chunk_0001` | 0.6936 | 36.3794 | 0.3012 |

结论：Top-1 正确，片段明确包含“无症状胆囊结石可不作治疗”。

### 3. 太阳之为病有哪些主要症状？

检索范围：古籍原文；精排耗时：55.12 秒。

| 排名 | source_type | chunk_id | vector | BM25 | rerank |
|---:|---|---|---:|---:|---:|
| 1 | classical_tcm | `canon-伤寒论-0025_chunk_0001` | 0.6882 | 11.7792 | 0.8158 |
| 2 | classical_tcm | `canon-伤寒论-0084_chunk_0477` | 0.6794 | - | 0.7260 |
| 3 | classical_tcm | `canon-伤寒论-0106_chunk_0001` | 0.6774 | - | 0.7022 |
| 4 | classical_tcm | `canon-伤寒论-0085_chunk_0050` | 0.7026 | - | 0.6552 |
| 5 | classical_tcm | `canon-伤寒论-0084_chunk_0388` | 0.6943 | 9.0527 | 0.6360 |

结论：Top-1 正确，明确包含“脉浮、头项强痛而恶寒”。

### 4. 偏头痛的中医病因是什么？

检索范围：全部；精排耗时：53.67 秒。

| 排名 | source_type | chunk_id | vector | BM25 | rerank |
|---:|---|---|---:|---:|---:|
| 1 | classical_tcm | `canon-金匮要略-0043_chunk_0184` | 0.7689 | 30.0928 | 0.7187 |
| 2 | classical_tcm | `canon-金匮要略-0043_chunk_0183` | 0.7079 | - | 0.4316 |
| 3 | classical_tcm | `canon-伤寒论-0077_chunk_0031` | 0.6853 | - | 0.4091 |
| 4 | classical_tcm | `canon-伤寒论-0080_chunk_0148` | 0.7014 | - | 0.3742 |
| 5 | classical_tcm | `canon-伤寒论-0075_chunk_0655` | 0.6719 | - | 0.3416 |

结论：Top-1 正确片段包含“偏头痛者，由风邪客于阳经……”。

### 5. 我头痛还恶心，可能是什么问题？

检索范围：全部；精排耗时：38.56 秒。

| 排名 | source_type | chunk_id | vector | BM25 | rerank |
|---:|---|---|---:|---:|---:|
| 1 | teacher_qa | `182_chunk_0001` | 0.6938 | - | 0.3203 |
| 2 | teacher_qa | `11306_chunk_0001` | - | 18.3210 | 0.2758 |
| 3 | teacher_qa | `18921_chunk_0001` | - | 15.9700 | 0.2671 |
| 4 | teacher_qa | `13320_chunk_0001` | - | 16.7311 | 0.2654 |
| 5 | teacher_qa | `19011_chunk_0001` | - | 16.2553 | 0.2623 |

结论：来源路由正确地优先了老师数据，但现有语料缺少适合现代症状鉴别诊断的资料，结果支持度不足。后续应导入现代医学/现代中医资料，并由 LLM 进行安全的综合回答。

## 八、自动化与评估结果

- 自动化测试：`18 passed`
- Streamlit：HTTP 200
- 老师 QA 固定抽样 200 条 fallback 混合检索评估：
  - Recall@1：0.985
  - Recall@3：0.995
  - Recall@5：1.0
  - MRR：0.990417
  - 字符 F1：0.433085

真实 BGE reranker 的 5 个问题验收状态均为 `ready`。由于当前仅有 CPU，真实精排约需 38-60 秒/问题；取消页面中的 reranker 勾选可使用快速 fallback。

## 九、运行与测试

正常启动，不需要设置环境变量：

```powershell
conda activate aiagent
cd E:\hsia_file\dsx\week16实训1\tcm_rag_qa
streamlit run app.py
```

CLI 使用真实 reranker：

```powershell
python run_qa.py --question "太阳之为病有哪些主要症状？" --search_scope classical
```

CLI 使用快速 fallback：

```powershell
python run_qa.py --question "什么类型的胆囊结石可不作治疗？" --search_scope teacher --no_reranker
```

运行测试：

```powershell
pytest -q
python -m src.evaluate --max_samples 200
```

只有新增/修改原始数据、切块参数或 Embedding 模型时，才需要重新构建：

```powershell
python run_build_index.py
```

## 十、下一阶段建议

1. 导入现代中医和公开现代医学资料，解决第一人称症状咨询的数据缺口。
2. 接入真正 LLM 生成，基于精排后的 Top-5 生成现代中文答案与引用。
3. 为古籍增加人工校验的 `modern_explanation`。
4. 建立古籍问答和现代口语问题专项测试集。

