# 基于检索增强阅读理解的中医文献智能问答系统

## 1. 项目简介

本项目面向《创新实践高级实训》的“阅读理解中医文献”任务。系统先从本地中医文献库检索相关片段，再基于片段生成或抽取答案，并同步返回引用依据、来源文档、相似度和推理耗时。

系统不是开放域聊天机器人。默认回答严格受本地文献约束；没有可靠依据时返回“文献中未明确提及”。

逐模块原理、输入输出、核心代码和 RAG 知识点见 [`MODULE_GUIDE.md`](MODULE_GUIDE.md)。

## 2. 系统架构

```text
原始 TXT/CSV/JSON/JSONL
        |
        v
统一加载 -> 文本清洗 -> 重叠切块 -> Embedding -> FAISS 索引
                                                   |
用户问题 -> Query Embedding -> Top-k 检索 --------+
                                   |
                                   v
                      RAG baseline / QA Reader / DeepSeek LLM
                                   |
                                   v
                    答案 + 引用 + 来源 + 分数 + 耗时
```

当前版本优先保证完整流程可运行，不进行生成式大模型微调。检索层使用“FAISS 稠密召回 + BM25 关键词召回 + 数据源路由 + 可选 BGE reranker”；回答层支持 DeepSeek LLM 综合回答、意图感知相关句抽取 baseline，以及可微调的抽取式 Reader。Reader 训练脚本已经提供，但不会在启动系统时自动训练。

每个文献片段包含 `source_type`：

- `teacher_qa`：老师提供的问答数据
- `classical_tcm`：中医古籍原文
- `modern_tcm`：现代中医资料
- `public_medical`：公开现代医学资料

第一人称医疗咨询在“全部”范围下会优先老师问答与现代资料，古籍仍可作为参考依据。

## 3. 环境安装

推荐创建独立 Python 3.10 环境：

```powershell
conda create -n tcm_rag python=3.10 -y
conda activate tcm_rag
cd tcm_rag_qa
pip install -r requirements.txt
```

Windows 环境如果 `pip install faiss-cpu` 失败，可改用：

```powershell
conda install -c conda-forge faiss-cpu -y
pip install streamlit sentence-transformers transformers pandas scikit-learn tqdm jieba pytest
```

需要 GPU 时，请根据本机 CUDA 版本从 PyTorch 官方渠道安装对应 PyTorch。CPU 环境也可运行，但构建索引和 Reader 推理速度较慢。

### 使用 imageprocessing GPU 环境

本机 `imageprocessing` 环境已经验证可使用 NVIDIA GeForce RTX 3060 Laptop GPU。项目默认使用 `TCM_DEVICE=auto`：检测到 CUDA 时，Embedding、BGE reranker 和可选 Reader 自动使用 GPU；没有 CUDA 时自动回退 CPU。Windows 上使用的 `faiss-cpu` 仍在 CPU 执行向量搜索，但该步骤通常很快，主要耗时模型已经转到 GPU。

```powershell
conda activate imageprocessing
cd E:\hsia_file\dsx\week16实训1\tcm_rag_qa

# 验证当前环境确实识别 GPU
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 启动 Web 页面，默认自动使用 GPU
streamlit run app.py
```

也可以显式指定设备和批量大小：

```powershell
$env:TCM_DEVICE="cuda"
$env:TCM_RERANKER_BATCH_SIZE="4"
$env:TCM_EMBEDDING_BATCH_SIZE="64"
streamlit run app.py
```

RTX 3060 6 GB 显存建议保持 reranker batch size 为 `4`；如果出现 CUDA 显存不足，可改为 `2`。切换运行设备不需要重新构建现有 FAISS/BM25 索引，只有新增数据或更换 Embedding 模型时才需要再次运行 `python run_build_index.py`。

## 4. 数据准备

将真实中医文献放入 `data/raw/`。加载器会递归读取：

- `.txt`：每个文件视为一篇文献，文件名作为标题。
- `.csv`：每行视为一篇文献。
- `.json`：支持对象列表、`documents/data/records/items` 列表和单文档对象。
- `.jsonl`：每行一个 JSON 对象。

统一文档格式：

```json
{
  "doc_id": "doc_0001",
  "title": "四君子汤相关文献",
  "content": "文献正文",
  "source": "原始文件或来源"
}
```

CSV/JSON 可自动识别常见中英文字段：

- 正文：`content`、`text`、`body`、`正文`、`内容`
- 标题：`title`、`name`、`标题`、`名称`
- 编号：`doc_id`、`document_id`、`id`、`编号`
- 来源：`source`、`url`、`来源`、`出处`

无法解析的文件会记录日志并跳过，不会中止整个任务。

### 导入 classical-tcm-canon 古籍数据集

项目提供可复现的导入脚本：

```powershell
python scripts/import_classical_tcm_canon.py
```

默认导入全部 115 部古籍到 `data/raw/classical_tcm_canon/`，并保留来源 README、
导入清单、作者、朝代、公版依据和验证等级。只导入多源验证的 Tier A 文本可使用：

```powershell
python scripts/import_classical_tcm_canon.py --ship_tier A
```

仓库元数据声明 `license=other/proprietary-commercial`，其 README 同时声明底层古籍为
公版文本。项目保留完整来源说明；对外重新分发前仍应自行核对使用要求。

当前项目已导入全部 115 部古籍。与老师数据合并后共有 5996 篇文档、35456 个检索片段，
其中 29391 个片段来自 classical-tcm-canon。

### 导入现代中医与公共医疗安全种子库

项目根目录下的 `tcm_modern_seed_pack/` 保留原始种子数据包。运行规范化导入脚本：

```powershell
python scripts/import_modern_seed_pack.py
```

脚本只导入两个互不重复的分类文件，不导入重复的 210 条合并版，并生成：

```text
data/raw/modern_tcm/modern_tcm_seed.json
data/raw/public_medical/public_medical_safety_seed.json
```

导入时会将 `id` 规范为 `doc_id`，优先把公开资料链接写入 `source`，并保留
`source_refs`、`category`、`keywords`、`safety_note` 和人工复核状态。没有公开链接的
条目会标记为 `manual_seed_unverified`，不应在报告中描述为已由权威来源逐条验证。

## 5. 构建索引

```powershell
python run_build_index.py
```

该命令依次执行读取、清洗、切块、向量化和 FAISS 索引构建，生成：

```text
data/processed/documents.json
data/processed/chunks.json
data/qa_samples/qa_samples.json
vector_store/faiss_index/index.faiss
vector_store/faiss_index/metadata.json
vector_store/faiss_index/index_config.json
```

指定自定义参数：

```powershell
python run_build_index.py `
  --raw_dir data/raw `
  --processed_path data/processed/documents.json `
  --index_dir vector_store/faiss_index `
  --embedding_model BAAI/bge-small-zh-v1.5 `
  --chunk_size 500 `
  --chunk_overlap 100
```

重复运行会重新构建并覆盖当前索引。Embedding 模型既可填写 Hugging Face 模型名，也可填写本地模型目录。
`index_config.json` 会记录 Embedding 模型、向量维度、切块参数和构建时间，便于复现实验。
如果原始 JSON/JSONL 记录包含 `annotations`、`qas` 或 `questions`，构建脚本还会自动导出问答标注，用于评估和后续 Reader 微调。

## 6. 命令行问答

DeepSeek LLM 综合回答：

```powershell
$env:LLM_API_KEY="<你的 DeepSeek API Key>"
python run_qa.py --question "四君子汤主要治疗什么证候？" --answer_mode api
```

不调用外部 API 的 baseline：

```powershell
python run_qa.py --question "四君子汤主要治疗什么证候？" --answer_mode baseline
```

指定检索范围或关闭 reranker：

```powershell
python run_qa.py --question "太阳之为病有哪些症状？" --search_scope classical
python run_qa.py --question "我偏头痛怎么办？" --search_scope all --no_reranker
```

抽取式 Reader：

```powershell
python run_qa.py --question "四君子汤主要治疗什么证候？" --mode reader
```

输出为 JSON，除问题、答案、依据和耗时外，还包含
`answer_mode_requested`、`answer_mode_used`、`structured_answer`、
`safety_notice` 和 `fallback_reason`。API 未配置或调用失败时自动使用 baseline。

## 7. 启动 Web 页面

```powershell
streamlit run app.py
```

页面默认使用 LLM 综合回答，并支持切换到 baseline 文献句子回答或抽取式 Reader。
LLM 会自动识别问题类型并选择输出结构：

- 知识解释类：简明回答、依据解释、引用依据
- 古籍解释类：原文含义、现代解释、引用依据
- 第一人称症状咨询类：简明回答、文献依据、可能相关方向、不能确定的原因、安全提醒

所有类型只能依据 evidence 回答，不允许编造引用或给出具体用药剂量；证据不足时明确返回
“当前文献中未明确提及”。页面同时展示引用编号、完整 evidence、来源、相似度和推理耗时。
如果已经训练 Reader，答案卡片还会展示 Reader 抽取答案、置信度、来源标题、来源片段编号和来源原文摘要；未训练时会提示运行 `python train_reader.py`。
索引不存在时，页面会提示先运行 `python run_build_index.py`。

当前 Web 页面采用产品化三栏布局：

- 左侧：导航、问答参数、LLM/Reranker/GPU 状态。
- 中间：问题输入、答案卡片、复制、收藏、反馈、证据与引用。
- 右侧：来源分布、检索详情、当前设置、相关性分数和安全提示。

交互功能：

- 点击左侧导航可切换“智能问答、历史记录、知识库、数据统计、系统设置”。
- 每次生成答案后自动写入当前会话历史记录。
- 历史记录可回填问题并展示当时答案，也可清空。
- “复制答案”会显示只读复制区，便于手动复制。
- “收藏”会保存当前问题、答案和证据。
- “反馈”会展开评分与文字反馈表单。
- 证据卡片支持“展开原文 / 收起原文”。
- 右侧“恢复默认设置”会重置 Top-k、阈值、检索范围、reranker 和回答模式。

## 8. 目录结构

```text
tcm_rag_qa/
├── data/
│   ├── raw/
│   ├── processed/
│   ├── qa_samples/
│   └── reader/
├── vector_store/faiss_index/
├── models/qa_reader/
├── scripts/
│   └── prepare_reader_data.py
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocess.py
│   ├── splitter.py
│   ├── build_index.py
│   ├── retriever.py
│   ├── reader_dataset.py
│   ├── reader.py
│   ├── generator.py
│   ├── llm_generator.py
│   ├── pipeline.py
│   ├── evaluate.py
│   ├── logger.py
│   ├── utils.py
│   └── ui/
│       ├── theme.py
│       ├── state.py
│       ├── components.py
│       ├── sidebar.py
│       ├── pages.py
│       └── renderers.py
├── tests/
├── app.py
├── run_build_index.py
├── run_qa.py
├── train_reader.py
├── predict_reader.py
├── evaluate_reader.py
├── requirements.txt
└── README.md
```

## 9. 模型说明

默认 Embedding 模型为 `BAAI/bge-small-zh-v1.5`。首次使用需要联网下载。网络受限时，可以提前下载模型并通过参数指定本地目录：

```powershell
python run_build_index.py --embedding_model D:\models\bge-small-zh-v1.5
```

也可以设置环境变量改变默认值：

```powershell
$env:TCM_EMBEDDING_MODEL="D:\models\bge-small-zh-v1.5"
$env:TCM_READER_MODEL="uer/roberta-base-chinese-extractive-qa"
$env:TCM_RERANKER_MODEL="D:\models\bge-reranker-v2-m3"
```

如果默认 Embedding 模型不可下载，可通过同一个参数切换到其他兼容的中文 Sentence-Transformers 模型；切换模型后必须重新构建索引。

当前 Embedding 模型已缓存，本项目默认离线优先加载，避免网络不稳定拖慢启动。首次在新环境下载时设置：

```powershell
$env:TCM_EMBEDDING_ALLOW_DOWNLOAD="1"
```

默认精排模型为 `BAAI/bge-reranker-v2-m3`。为避免首次演示时意外下载大型模型，系统默认只加载本地缓存；模型不存在或加载失败时自动使用 FAISS、BM25、RRF、词项覆盖率和来源路由组成的 fallback 分数。允许联网下载时设置：

```powershell
$env:TCM_RERANKER_ALLOW_DOWNLOAD="1"
```

可使用 `$env:TCM_ENABLE_RERANKER="0"` 全局关闭精排；也可在页面取消勾选，或在 CLI 使用 `--no_reranker`。

当前项目已经下载模型到 `models/reranker/bge-reranker-v2-m3/`，程序会自动发现并使用，不需要额外设置环境变量。

默认 Reader 路径为 `models/qa_reader/`。目录为空或模型加载失败时，Reader 会返回明确错误，Hybrid RAG、DeepSeek LLM 和 baseline 仍可正常使用。

### Reader 阅读理解模型微调闭环

Reader 是抽取式阅读理解模型，职责是从 `question + evidence context` 中预测答案 span。它不替代 Hybrid RAG：检索器负责找证据，Reader 负责从证据中抽取短答案，LLM 负责基于 evidence 和 Reader 结果组织自然语言回答。

1. 从 QA 标注构造 Reader 数据：

```powershell
python scripts/prepare_reader_data.py
```

该命令读取 `data/qa_samples/qa_samples.json`，只保留 `answer_in_context=true` 且 `context.find(answer)` 成功的样本，按 `relevant_doc_id/doc_id` 分组划分 train/dev/test，输出：

```text
data/reader/train.json
data/reader/dev.json
data/reader/test.json
data/reader/reader_data_stats.json
```

2. 微调 Reader：

```powershell
python train_reader.py --model_name hfl/chinese-macbert-base --epochs 2 --batch_size 4 --max_length 384 --stride 128
```

默认使用 `hfl/chinese-macbert-base`，CUDA 可用时自动启用 fp16。8GB 显存建议保持 `batch_size=4`、`gradient_accumulation_steps=2`。模型和 tokenizer 保存到 `models/qa_reader/`，训练摘要保存到 `report_assets/reader_training/`。

如果当前环境是 `torch<2.6` 且默认模型只有 `pytorch_model.bin` 权重，Transformers 可能因安全限制拒绝加载。训练脚本会自动 fallback 到包含 `model.safetensors` 的 `google-bert/bert-base-chinese`。也可以手动指定：

```powershell
python train_reader.py --model_name google-bert/bert-base-chinese --epochs 2 --batch_size 4
```

如果坚持使用 MacBERT，可升级 PyTorch 到 2.6 或准备 safetensors 格式的本地 MacBERT 模型。

3. 单条 Reader 推理：

```powershell
python predict_reader.py --question "四君子汤由哪些药物组成？" --context "四君子汤由人参、白术、茯苓、甘草组成，具有益气健脾之功。"
```

4. Reader 专项评估：

```powershell
python evaluate_reader.py --model_dir models/qa_reader --test_file data/reader/test.json
```

输出 `report_assets/reader_eval/` 下的完整评估文件：

```text
reader_eval_results.json
reader_error_cases.json
error_type_summary.json
error_type_examples.json
error_analysis_report.md
question_type_metrics.json
answer_length_metrics.json
confidence_bucket_metrics.json
```

指标包含 EM、normalized_EM、contains_match、字符级 Precision/Recall/F1、平均预测耗时、问题类型分层、答案长度分层、confidence 分桶和错误类型统计。EM 是严格边界匹配指标；中文中医问答中，模型经常预测出语义正确但边界不同的答案，因此不能只看 EM，还应同时报告 normalized_EM、contains_match、字符级 F1 和人工语义正确率。

当前 Reader 更适合短答案抽取型问题，例如“由哪些药物组成、主治什么、出自哪里、什么证候”；长解释型问题，如“为什么、有哪些功效、怎么办、如何调理”，应交给 RAG + LLM 基于 evidence 总结。Reader 在系统中的定位是辅助抽取模块，而不是最终问答模块。

5. 构建 Reader v2 短答案数据集：

```powershell
python scripts/prepare_reader_short_data.py
```

输出：

```text
data/reader_short/train.json
data/reader_short/dev.json
data/reader_short/test.json
data/reader_short/reader_short_stats.json
data/reader_long_or_generative/train.json
data/reader_long_or_generative/dev.json
data/reader_long_or_generative/test.json
```

短答案数据集会过滤无效极短答案，并把“为什么 / 有哪些 / 如何 / 怎么办 / 调理 / 方法有哪些 / 功效有哪些”等总结型问题单独放入 `reader_long_or_generative/`。建议用短答案数据集训练 Reader v2：

```powershell
python train_reader.py --data_dir data/reader_short --output_dir models/qa_reader_short --epochs 2 --batch_size 4
```

6. Web 页面查看：

```powershell
streamlit run app.py
```

训练完成后，RAG 模式会在结果中附加 Reader 抽取答案；`mode=reader` 会直接返回 Reader 在 Top-k evidence 中置信度最高的 span。未训练 Reader 时页面不会崩溃，只显示“未训练 Reader，可运行 python train_reader.py 生成模型”。

DeepSeek API 模式默认使用 `deepseek-v4-flash`，只从环境变量读取 Key：

```powershell
$env:LLM_API_KEY="<你的 DeepSeek API Key>"
$env:LLM_MODE="api"
$env:LLM_MODEL_NAME="deepseek-v4-flash"
streamlit run app.py
```

LLM 只接收精排后的 Top-5 文献。它必须返回结构化 JSON，并引用实际支持回答的片段。
API Key 缺失、请求超时、限流、服务端错误、无效 JSON、空回答或无有效引用时，
系统自动降级到 baseline，不会导致 CLI 或页面崩溃。问题和 Top-5 文献片段会发送给
DeepSeek，请勿放入隐私或敏感信息。

## 10. 参数说明

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `embedding_model` | `BAAI/bge-small-zh-v1.5` | Embedding 模型名或本地路径 |
| `chunk_size` | `500` | 单个片段最大字符数 |
| `chunk_overlap` | `100` | 相邻片段重叠字符数 |
| `top_k` | `5` | 最大召回片段数 |
| `score_threshold` | `0.3` | 最低余弦相似度 |
| `mode` | `rag` | `rag` 或 `reader` |
| `answer_mode` | `api` | `baseline`、`api` 或预留的 `local` |
| `search_scope` | `all` | `all`、`teacher`、`classical` 或 `modern` |
| `no_reranker` | `false` | CLI 中关闭 BGE reranker，直接使用 fallback |
| `LLM_API_BASE` | `https://api.deepseek.com` | OpenAI-compatible API 地址 |
| `LLM_MODEL_NAME` | `deepseek-v4-flash` | API 模型名 |
| `LLM_TEMPERATURE` | `0.1` | 生成随机性 |
| `LLM_MAX_TOKENS` | `1000` | 最大输出 token 数 |
| `LLM_TIMEOUT` | `90` | API 超时时间，单位秒 |

FAISS 和 BM25 默认各召回 Top-30，再按 `chunk_id` 合并，使用融合分筛选 Top-30 进入 BGE reranker，最终返回 Top-5。候选保留 `vector_score`、`bm25_score`、`source_type`、`reranker_model_score` 和 `rerank_score`。最终 `rerank_score` 融合模型分与混合召回分，降低精排模型误判风险。

## 11. 实验评估

在 `data/qa_samples/` 放入 CSV、JSON 或 JSONL 格式的评估样本。推荐字段：

```text
question,answer,relevant_doc_id,relevant_chunk_id,relevant_source
```

多个相关值可使用 `|` 分隔。运行：

```powershell
python -m src.evaluate --max_samples 200
```

输出 `evaluation_results.json`，包含：

- 检索指标：Recall@1、Recall@3、Recall@5、MRR
- 问答指标：标准化 EM、字符级 F1
- 性能指标：平均端到端耗时

没有评估样本时，程序会创建 `data/qa_samples/evaluation_template.csv`，用于人工补充标准答案和相关文档，不会伪造实验结果。
数据量较大时先用 `--max_samples 200` 进行固定随机抽样评估；最终实验可移除该参数运行全量评估。

运行自动化测试：

```powershell
pytest -q
```

## 12. 常见问题

**运行后提示没有可处理文献**

当前 `data/raw/` 为空。请放入真实中医文献后重新运行构建索引命令。

**模型下载失败**

检查网络和 Hugging Face 访问情况，或下载模型到本地后使用 `--embedding_model` 指定路径。

**Windows 无法安装 FAISS**

创建 Python 3.10 Conda 环境，并运行 `conda install -c conda-forge faiss-cpu`。
项目已内置 FAISS 中文路径中转读写，允许项目目录包含中文；如仍遇到原生库路径问题，可将项目迁移到纯英文路径后重试。

**Reader 模式不可用**

Reader 是可选功能。将兼容 Transformers QA pipeline 的模型放入 `models/qa_reader/`，或设置 `TCM_READER_MODEL`。

**检索结果为空**

先确认索引已构建，再适当降低 `score_threshold`。如果长期召回效果差，应检查数据质量、切块大小和 Embedding 模型。

**Reranker 显示 fallback 综合排序**

当前环境中未缓存 reranker，或模型加载失败。系统仍可正常使用混合检索；设置 `TCM_RERANKER_MODEL` 为本地模型路径，或允许联网下载。

**LLM 综合回答显示已自动降级**

确认启动 Streamlit 前已经在同一个 PowerShell 窗口设置 `LLM_API_KEY`。
系统也会在 API 超时、限流、返回无效 JSON 或没有有效引用时自动使用 baseline；
具体原因显示在页面和返回 JSON 的 `fallback_reason` 中。

## 13. 后续优化方向

1. 对 DeepSeek LLM 答案开展人工准确率与引用支持率评估。
2. 使用课程 QA 标注数据微调抽取式 Reader，并记录训练参数与权重。
3. 为古籍增加人工校验的 `modern_explanation` 字段。
4. 构建中医术语、方剂别名和同义词词表，改善古汉语与专业词召回。
5. 整理至少五类 Badcase，比较切块参数、检索方式和模型版本。
6. 在 `report_assets/` 中补充架构图、实验图表和运行截图。
