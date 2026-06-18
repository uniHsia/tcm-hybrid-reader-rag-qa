# 中医文献 RAG 问答系统模块学习指南

## 一、先理解整个系统

系统的数据流如下：

```text
原始文献
  -> 统一读取
  -> 文本清洗
  -> 长文本切块
  -> Embedding 向量化
  -> FAISS 向量索引

用户问题
  -> 问题 Embedding
  -> FAISS Top-k 检索
  -> RAG baseline 或抽取式 Reader
  -> 答案、依据、来源、分数、耗时
```

RAG 是 Retrieval-Augmented Generation，即检索增强生成。核心思想不是让模型凭记忆回答，而是先从文献库查找依据，再基于依据回答。

当前数据集统计：

- 老师提供的文献记录：5881 篇
- classical-tcm-canon：已导入 115 部完整古籍
- 合并后文档：5996 篇
- 合并后片段：35456 个，其中古籍片段 29391 个
- QA 标注：18478 条
- 答案能直接在上下文中找到：18458 条
- Embedding 模型：`BAAI/bge-small-zh-v1.5`
- 向量维度：512

导入古籍数据：

```powershell
python scripts/import_classical_tcm_canon.py
python run_build_index.py
```

当前联合索引的 50 条固定随机 QA 抽样评估中，Recall@1/3/5 与 MRR 均为 1.0。

## 二、基础设施模块

### 1. `src/config.py`

**原理**

把路径和默认参数集中管理，避免在不同脚本中写死路径。

**输入**

- 项目根目录
- 可选环境变量 `TCM_EMBEDDING_MODEL`
- 可选环境变量 `TCM_READER_MODEL`

**输出**

`DEFAULT_SETTINGS` 配置对象，包含数据路径、索引路径、模型名和默认参数。

**核心代码**

```python
@dataclass(frozen=True)
class Settings:
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    chunk_size: int = 500
    chunk_overlap: int = 100
    top_k: int = 5
    score_threshold: float = 0.3
```

**需要掌握**

- 配置与业务代码分离
- 环境变量适合切换模型和部署环境
- `pathlib.Path` 比字符串拼接路径更可靠

### 2. `src/logger.py`

**原理**

日志同时写入终端和 `logs/tcm_rag_qa.log`。程序遇到损坏文件、模型失败或索引错误时记录原因，而不是直接崩溃。

**输入**

日志等级、日志文件路径和各模块产生的日志消息。

**输出**

控制台日志与文件日志。

**核心代码**

```python
logger.addHandler(logging.StreamHandler())
logger.addHandler(logging.FileHandler(target, encoding="utf-8"))
```

**需要掌握**

- 工程系统必须可观测
- `INFO` 记录流程，`WARNING` 记录可恢复问题，`ERROR` 记录失败

### 3. `src/utils.py`

**原理**

封装 JSON 读写、稳定 ID、文本匹配标准化和参数校验，减少重复代码。

**主要输入输出**

- `read_json(path) -> Python 对象`
- `write_json(data, path) -> JSON 文件`
- `stable_id(prefix, value) -> 稳定哈希 ID`
- `normalize_for_match(text) -> 去标点文本`

## 三、数据处理模块

### 4. `src/data_loader.py`

**原理**

不同来源的数据字段不统一，因此先转换成统一文档结构：

```json
{
  "doc_id": "1240",
  "title": "中医问答系统",
  "content": "文献正文",
  "source": "中医问答系统.json"
}
```

加载器递归读取 TXT、CSV、JSON、JSONL，并自动识别 `content/text/正文`、`title/name/标题` 等常见字段。

**输入**

`data/raw/` 目录。

**输出**

- `load_documents(...) -> list[dict]`
- `load_qa_samples(...) -> list[dict]`
- 自动导出的 `data/qa_samples/qa_samples.json`

**核心代码**

```python
content = _first_value(record, CONTENT_KEYS)
doc_id = _first_value(record, ID_KEYS)
annotations = _first_value(record, ANNOTATION_KEYS)
```

**当前数据适配**

原始记录字段为 `id / text / annotations`。其中 `annotations` 内的 `Q/A` 会自动转成评估样本。

**需要掌握**

- RAG 文献库和 QA 标注是两类数据
- 文献库用于检索，QA 标注用于训练或评估
- 数据加载必须容错，单个坏文件不能中止全流程

### 5. `src/preprocess.py`

**原理**

降低格式噪声，让相同语义得到更稳定的 Embedding。当前处理包括：

- 删除空行、独立页码和多余空格
- 将字面量 `\n` 恢复成真实换行
- 统一中文标点
- 删除数据中的孤立外层引号
- 保留方剂名、药材名、证候名等正文内容

**输入**

统一文档列表。

**输出**

`data/processed/documents.json`。

**核心代码**

```python
text = text.replace("\\n", "\n")
line = re.sub(r"[ \t\f\v]+", " ", line).strip()
if PAGE_NUMBER_PATTERN.fullmatch(line):
    continue
```

**需要掌握**

- 清洗不是越多越好
- 不能使用会误删中医术语的激进规则
- 索引数据清洗方式改变后必须重新构建索引

### 6. `src/splitter.py`

**原理**

Embedding 模型和 Reader 都有最大上下文长度，长文档必须切块。系统优先在段落和句号处切分，无法找到边界时才按字符长度切分。

`chunk_overlap=100` 表示相邻片段重复约 100 个字符，避免答案恰好被切断。

**输入**

清洗文档、`chunk_size=500`、`chunk_overlap=100`。

**输出**

`data/processed/chunks.json`，每条包含 `doc_id/chunk_id/title/content/source`。

**核心代码**

```python
end = _choose_boundary(text, start, maximum_end, minimum_end)
next_start = max(0, end - chunk_overlap)
```

**需要掌握**

- 块太大：语义不聚焦、检索噪声增加
- 块太小：上下文不足、答案容易被切断
- overlap 提高完整性，但会增加索引数量和重复召回

## 四、向量检索模块

### 7. `src/build_index.py`

**原理**

Embedding 模型把文本映射成向量。语义相似的文本在向量空间中距离更近。

系统先对向量做 L2 归一化，再使用 FAISS `IndexFlatIP`：

```text
归一化后：余弦相似度 cosine(q, d) = q · d
```

`IndexFlatIP` 是精确内积检索，不进行近似压缩，适合当前 6065 个片段的小型文献库。

**输入**

文献 chunks、Embedding 模型名或本地路径、索引目录。

**输出**

- `index.faiss`：向量索引
- `metadata.json`：向量对应的原文和来源
- `index_config.json`：模型、维度、切块参数和构建时间

**核心代码**

```python
vectors = model.encode(texts, normalize_embeddings=True)
index = faiss.IndexFlatIP(vectors.shape[1])
index.add(vectors)
```

项目还通过 ASCII 临时路径中转，解决 FAISS 在 Windows 下不能直接读写中文路径的问题。

**需要掌握**

- Embedding 不负责生成文字，只负责语义表示
- 建库和查询必须使用同一个 Embedding 模型
- 小数据适合 Flat 精确索引，大数据可使用 IVF、HNSW 等近似索引

### 8. `src/retriever.py`

**原理**

问题同时进入 FAISS 稠密检索和 BM25 关键词检索，各召回 Top-30。系统按 `chunk_id` 合并候选，应用数据源筛选与个人咨询路由，再使用 BGE reranker 精排；模型不可用时自动使用融合分排序。

**输入**

问题、`top_k`、`score_threshold`、`search_scope`、`use_reranker`。

**输出**

```json
{
  "content": "相关片段",
  "vector_score": 0.74,
  "bm25_score": 18.6,
  "source_type": "teacher_qa",
  "rerank_score": 0.91,
  "title": "中医问答系统",
  "source": "中医问答系统.json",
  "chunk_id": "1240_chunk_0001",
  "doc_id": "1240"
}
```

**核心代码**

```python
vector_results = self.vector_retriever.search(query, top_k=30)
bm25_results = self.bm25_retriever.search(query, top_k=30)
candidates = self._merge_candidates(query, vector_results, bm25_results, search_scope)
ranked = self.reranker.rerank(query, candidates, top_k, search_scope)
```

**需要掌握**

- Top-k 控制候选数量
- 阈值过高会漏召回，过低会引入无关片段
- Dense Retrieval 擅长语义召回，但可能不如 BM25 擅长精确关键词匹配
- BM25 擅长方剂名、病名、古籍原句等精确术语
- Cross-Encoder reranker 同时阅读问题和片段，排序通常优于单独比较向量
- Reranker 失败必须可降级，不能使整个问答系统不可用

## 五、问答模块

### 9. `src/generator.py`

**原理**

该模块保留确定性的 RAG baseline：

1. FAISS 和 BM25 各召回 Top-30；
2. 按 `chunk_id` 合并去重，并保留向量分、BM25 分和来源类型；
3. 根据检索范围和第一人称医疗咨询进行来源路由；
4. 使用 BGE reranker 精排；模型不可用时自动使用融合分排序；
5. 从最终 Top-3 文献片段中结合问题意图和句子质量选择答案句；
6. 同时返回引用依据。

真正的 LLM 综合生成由 `src/llm_generator.py` 完成；baseline 同时作为 API 失败时的降级路径。

**输入**

问题和检索片段。

**输出**

`answer/evidence/prompt`。

**核心代码**

```python
score = _sentence_score(sentence, keywords)
candidates.sort(key=lambda item: (-item[0], item[1]))
```

**需要掌握**

- 当前 baseline 是规则抽取，不是真正的 LLM 生成
- Grounding 表示回答受到检索依据约束
- Prompt 中的“只能根据文献回答”用于降低幻觉，但不能完全消除幻觉

### 9.1 `src/llm_generator.py`

**原理**

LLM 生成器把精排 Top-5 片段编号后发送给 DeepSeek OpenAI-compatible API。
系统先按“第一人称症状咨询 > 古籍解释 > 知识解释”的优先级识别问题类型，再选择 JSON：

- 知识解释：简明回答、依据解释、引用
- 古籍解释：原文含义、现代解释、引用
- 第一人称症状咨询：简明回答、文献依据、可能相关方向、不能确定的原因、安全提醒

程序会校验引用编号和结构；Key 缺失、请求失败、无效 JSON、空回答或无有效引用时，
自动调用 `RAGGenerator` baseline。

**输入**

`question/retrieved_docs/mode`，其中 `mode` 支持 `baseline/api/local`。

**输出**

`answer/evidence/structured_answer/answer_mode_used/safety_notice/fallback_reason`。

**需要掌握**

- LLM 负责综合生成，Embedding 和 reranker 负责找到证据，三者职责不同
- Prompt 约束不能完全消除幻觉，因此必须校验引用并保留 fallback
- 第一人称医疗咨询需要安全提醒，不能直接诊断或建议自行用药
- 所有类型都禁止输出具体用药剂量；证据不足时返回“当前文献中未明确提及”

### 10. `src/reader.py`

**原理**

抽取式 Reader 接收 `question + context`，从原文中预测答案开始和结束位置，适合回答“谁、什么证候、哪种药”等答案可直接在原文找到的问题。

**输入**

问题和检索上下文。

**输出**

`answer/confidence/error`。

**核心代码**

```python
self._pipeline = pipeline("question-answering", model=model_path)
result = self._pipeline(question=question, context=context)
```

当前项目已经补充 Reader 微调闭环，但不会自动训练模型。`models/qa_reader/` 为空时，Reader 会返回明确错误，不影响 Hybrid RAG、DeepSeek LLM 或 baseline。

**需要掌握**

- 抽取式 QA 输出原文片段，幻觉风险低
- 生成式 QA 能总结多段内容，但可能产生幻觉
- 当前 18478 条 QA 标注可用于后续 Reader 微调

### 10.1 Reader 数据构造与微调脚本

**原理**

老师 QA 标注中已有 `question/context/answer/answer_in_context/relevant_doc_id`。Reader 训练需要 `answer_start`，因此项目通过 `context.find(answer)` 自动生成字符级起点，再映射到 token 级 `start_positions/end_positions`。

**数据准备命令**

```powershell
python scripts/prepare_reader_data.py
```

**输出**

```text
data/reader/train.json
data/reader/dev.json
data/reader/test.json
data/reader/reader_data_stats.json
```

**样本格式**

```json
{
  "id": "sample_id",
  "question": "四君子汤由哪些药物组成？",
  "context": "四君子汤由人参、白术、茯苓、甘草组成。",
  "answers": {
    "text": ["人参、白术、茯苓、甘草"],
    "answer_start": [5]
  },
  "doc_id": "650",
  "source": "中医问答系统.json"
}
```

**训练命令**

```powershell
python train_reader.py --model_name hfl/chinese-macbert-base --epochs 2 --batch_size 4 --max_length 384 --stride 128
```

当前 `imageprocessing` 环境为 `torch 2.5.1` 时，`hfl/chinese-macbert-base` 的 `.bin` 权重可能被新版 Transformers 拒绝加载。训练脚本已加入自动 fallback：默认模型失败时会改用带 `model.safetensors` 的 `google-bert/bert-base-chinese`。也可直接运行：

```powershell
python train_reader.py --model_name google-bert/bert-base-chinese --epochs 2 --batch_size 4
```

**训练核心**

```python
tokenizer(
    questions,
    contexts,
    truncation="only_second",
    return_overflowing_tokens=True,
    return_offsets_mapping=True,
)
```

长 context 会被滑窗切分。如果答案完整落在当前窗口内，写入 token 级起止位置；如果答案不在当前窗口内，该窗口标签标为 CLS，避免错误监督。

**预测与评估**

```powershell
python predict_reader.py --question "四君子汤由哪些药物组成？" --context "四君子汤由人参、白术、茯苓、甘草组成。"
python evaluate_reader.py --model_dir models/qa_reader --test_file data/reader/test.json
```

`evaluate_reader.py` 输出 EM、字符级 F1、平均预测耗时和错误样例。Reader 训练完成后，Pipeline 会对 Top-k evidence 逐条抽取答案，选择最高置信度结果，并把 `reader_answer/reader_confidence/reader_source_chunk_id` 一起返回给 Web 页面和 LLM prompt。

Reader 评估已经升级为分层分析：除 EM 外，还输出 normalized_EM、contains_match、字符级 Precision/Recall/F1、问题类型分层、答案长度分层、confidence 分桶和错误类型统计。第一版 Reader 的主要结论是：短答案效果明显好于长解释答案，`confidence >= 0.15` 的抽取结果质量显著更高。推荐用短答案数据集训练 v2：

```powershell
python scripts/prepare_reader_short_data.py
python train_reader.py --data_dir data/reader_short --output_dir models/qa_reader_short --epochs 2 --batch_size 4
```

### 11. `src/pipeline.py`

**原理**

Pipeline 是编排层，负责把检索、RAG/Reader、错误处理和耗时统计串联起来。

**输入**

`question/mode/answer_mode/top_k/score_threshold`。

**输出**

```json
{
  "question": "...",
  "answer": "...",
  "mode": "rag",
  "evidence": [],
  "latency": 0.08,
  "message": "",
  "answer_mode_used": "api",
  "structured_answer": {},
  "safety_notice": "",
  "fallback_reason": "",
  "reader_used": true,
  "reader_answer": "人参、白术、茯苓、甘草",
  "reader_confidence": 0.91,
  "reader_source_chunk_id": "650_chunk_0001"
}
```

**核心代码**

```python
retrieved_docs = self.retriever.search(question, top_k, score_threshold)
generated = self.llm_generator.generate(question, retrieved_docs, mode=answer_mode)
```

**需要掌握**

- Pipeline 统一接口可以让 CLI、Web 和评估复用同一套逻辑
- 模型模块应可替换，失败时不应让整个系统不可用
- Reader 是 RAG 的补充：检索找上下文，Reader 抽取 span，LLM 负责解释和组织答案

## 六、交互与评估模块

### 12. `run_build_index.py`

**作用**

一键执行：

```text
读取 -> 导出 QA 标注 -> 清洗 -> 切块 -> Embedding -> FAISS
```

数据、清洗规则、切块参数或 Embedding 模型变化后，需要重新运行。

### 13. `run_qa.py`

**作用**

提供命令行问答入口，将 Pipeline 结果格式化为 JSON。

```powershell
python run_qa.py --question "什么类型的胆囊结石可不作治疗？"
```

### 14. `app.py`

**原理**

Streamlit 将 Python 问答流程包装成 Web 页面。`st.cache_resource` 缓存索引和模型，避免每次点击都重新加载。

**输入**

页面中的问题、Top-k、阈值、检索范围和回答模式。

**输出**

结构化答案、引用依据、安全提醒、来源、相似度和耗时。

**核心代码**

```python
@st.cache_resource
def load_pipeline():
    return TCMQAPipeline()
```

### 15. `src/evaluate.py`

**原理**

检索和答案需要分开评估：

- Recall@k：正确文档是否出现在前 k 个结果中
- MRR：正确文档排名越靠前，分数越高
- EM：预测答案与标准答案是否完全一致
- 字符 F1：预测答案和标准答案字符重合程度
- 平均耗时：系统效率

**输入**

`data/qa_samples/qa_samples.json` 和已构建索引。

**输出**

`evaluation_results.json`。

**当前 20 条固定随机样本结果**

```text
Recall@1 = 1.0
Recall@3 = 1.0
Recall@5 = 1.0
MRR = 1.0
EM = 0.0
字符 F1 ≈ 0.249
```

这说明检索模块能找到正确文档，但 baseline 返回完整相关句，而标准答案通常是很短的抽取片段，所以 EM 很低。不能把检索指标高直接解释为最终问答效果好。

## 七、你必须掌握的 LLM/RAG 知识点

### Embedding 与 LLM 的区别

- Embedding 模型：把文字变成向量，用于比较语义相似度。
- 生成式 LLM：根据上下文逐 token 生成文字。
- 抽取式 Reader：从上下文中定位答案片段。

### RAG 的价值

- 知识可更新：修改文献并重建索引即可。
- 可解释：答案能展示引用来源。
- 降低幻觉：模型有明确的外部依据。
- 限制：检索错误会直接导致后续回答错误。

### RAG 的主要误差来源

```text
数据噪声
  -> 切块不合理
  -> Embedding 召回错误
  -> 排序错误
  -> Reader/LLM 理解错误
  -> 答案后处理错误
```

### 当前系统下一步最值得做的优化

1. 使用现有 QA 标注微调中文抽取式 Reader，改善 EM 和 F1。
2. 接入本地 Qwen，使用严格 Prompt 生成简洁回答。
3. 为古籍增加白话解释并进行双字段检索。
4. 构建独立的古籍和现代口语问题评估集。
5. 对不同 `chunk_size/chunk_overlap/score_threshold` 做消融实验。

## 八、当前推荐运行顺序

索引已经构建完成，平时不需要重复构建：

```powershell
conda activate aiagent
cd E:\hsia_file\dsx\week16实训1\tcm_rag_qa
python run_qa.py --question "什么类型的胆囊结石可不作治疗？"
streamlit run app.py
python -m src.evaluate --max_samples 200
pytest -q
```

仅当原始数据、清洗规则、切块参数或 Embedding 模型发生变化时，再运行：

```powershell
python run_build_index.py
```
