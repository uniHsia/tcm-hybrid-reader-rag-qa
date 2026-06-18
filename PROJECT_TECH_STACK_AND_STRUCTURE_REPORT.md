# PROJECT_TECH_STACK_AND_STRUCTURE_REPORT

生成日期：2026-06-16  
项目路径：`E:\hsia_file\dsx\week16实训1\tcm_rag_qa`  
审查范围：项目代码、配置、README、requirements、数据目录、索引文件、测试文件、阶段报告与数据说明文件。  
审查原则：只做轻量读取与统计，不执行训练、不重建索引、不修改业务代码。

---

# 1. 项目总体概述

当前项目是一个面向中医文献的本地知识库问答系统，核心目标是把老师提供的中医问答数据、古籍数据集、现代中医种子资料和公共医疗安全资料统一加载、清洗、切块、向量化，并通过检索增强方式回答用户问题。系统不是单纯的普通聊天机器人，也不是只训练一个传统阅读理解模型；它目前更准确地说是一个 **Hybrid RAG + 可选 Reader 的中医文献智能问答系统**。

从技术形态看，当前系统包含 FAISS 向量检索、BM25 关键词检索、数据源路由、BGE reranker 精排、DeepSeek OpenAI-compatible API 生成式回答、规则式 baseline 回答，以及可选的 Transformers 抽取式 Reader 接口。因此它已经超过 Naive RAG，属于较完整的 **Hybrid RAG**。由于 Reader 目前只是可插拔推理接口，未发现本项目内有阅读理解模型训练流程，所以还不能严格称为完整 Reader-RAG 训练系统。系统也没有多步工具规划、查询分解、外部工具调用闭环，因此不是 Agentic RAG。

系统输入有两类：一类是原始知识库数据，位于 `data/raw/`，支持 JSON、JSONL、CSV、TXT 等格式；另一类是用户问题，可通过命令行 `run_qa.py` 或 Streamlit 页面 `app.py` 输入。系统输出是结构化问答结果，包括问题、答案、回答模式、引用 evidence、来源、`source_type`、FAISS 向量分、BM25 分、rerank 分、推理耗时、安全提醒和 fallback 原因。用户最终可以通过 `streamlit run app.py` 使用图形化页面，也可以通过 `python run_qa.py --question "...问题..."` 使用命令行。

当前项目在本机 workspace 中已经具备完整索引文件、BM25 索引、本地 reranker 模型和 Streamlit 页面；自动化测试结果为 `36 passed, 1 warning`。因此在依赖安装正确、FAISS 索引存在的情况下，baseline、混合检索、reranker 和 Web 页面可以完整运行。DeepSeek LLM 模式需要配置 `LLM_API_KEY`；如果未配置或 API 调用失败，系统会自动降级到 baseline，不会导致页面崩溃。Reader 模式需要有效 QA 模型目录，目前 `models/qa_reader/` 为空，因此 Reader 不是主要可用能力。

---

# 2. 项目目录结构说明

| 路径 | 类型 | 作用 | 是否核心文件 | 备注 |
| -- | -- | -- | ------ | -- |
| `app.py` | Python 前端入口 | Streamlit 产品化前端入口，初始化 session_state、注入 CSS、加载 pipeline、渲染页面 | 是 | 使用 `st.cache_resource` 缓存 `TCMQAPipeline` |
| `run_build_index.py` | CLI 脚本 | 读取原始数据、清洗、切块、构建 FAISS、构建 BM25、导出 QA 样本 | 是 | 新增数据后需要运行 |
| `run_qa.py` | CLI 脚本 | 命令行单轮问答，支持 `rag/reader`、`answer_mode`、检索范围、reranker 开关 | 是 | 输出 JSON |
| `requirements.txt` | 依赖配置 | 记录 PyTorch、Transformers、Sentence-Transformers、FAISS、Streamlit、Jieba 等依赖 | 是 | 未发现 `pyproject.toml`、`environment.yml`、Dockerfile |
| `README.md` | 项目说明 | 运行步骤、架构、模型、评估、FAQ | 是 | 内容较完整 |
| `MODULE_GUIDE.md` | 模块说明文档 | 模块原理、输入输出、RAG 知识点说明 | 是 | 教学说明用途 |
| `src/config.py` | 配置模块 | 统一路径、模型名、chunk 参数、top_k、reranker、LLM API 配置 | 是 | 使用 `dataclass Settings` |
| `src/logger.py` | 日志模块 | 配置项目 logger | 是 | 日志写入 `logs/tcm_rag_qa.log` |
| `src/utils.py` | 工具模块 | JSON 读写、稳定 ID、文本归一化、词项别名、lexical overlap | 是 | BM25、baseline、评估共用 |
| `src/runtime.py` | 运行设备模块 | 自动选择 `cuda/cpu`，展示 GPU 信息 | 是 | 当前环境 CUDA 可用 |
| `src/data_loader.py` | 数据加载 | 递归读取 TXT/CSV/JSON/JSONL，统一为 `doc_id/title/content/source/source_type` | 是 | 也可导出嵌入式 QA 标注 |
| `src/preprocess.py` | 文本清洗 | 去空行、多余空格、页码、统一部分中文标点 | 是 | 保留中医术语，不做复杂术语归一 |
| `src/splitter.py` | 长文本切块 | 按换行、句号、问号、叹号、分号优先切块，支持 overlap | 是 | 默认 500/100 |
| `src/build_index.py` | 向量索引构建 | 加载 SentenceTransformer，归一化 embedding，构建 FAISS `IndexFlatIP` | 是 | 处理中文路径下 FAISS 读写 |
| `src/bm25_retriever.py` | BM25 检索 | Jieba 搜索模式分词、构建/加载 BM25 倒排索引 | 是 | 保存为 `bm25_index.pkl` |
| `src/retriever.py` | 混合检索编排 | FAISS Top-30 + BM25 Top-30 合并、融合排序、reranker 精排、去重 | 是 | RAG 核心模块 |
| `src/reranker.py` | 精排模块 | BGE Cross-Encoder reranker，失败自动 fallback | 是 | 当前本地模型已存在 |
| `src/source_router.py` | 来源路由 | 推断 `source_type`、检索范围过滤、第一人称医疗咨询路由加权 | 是 | 支持 `teacher/classical/modern/all` |
| `src/generator.py` | baseline 生成 | 规则式句子抽取，构造严格 RAG prompt | 是 | 无 LLM 时兜底 |
| `src/llm_generator.py` | LLM 生成 | DeepSeek API 调用、结构化 JSON 校验、安全提示、引用校验、fallback | 是 | API key 从环境变量读取 |
| `src/reader.py` | 抽取式 Reader | Transformers `pipeline("question-answering")` 可选接口 | 半核心 | 未发现本地 reader 权重 |
| `src/pipeline.py` | 端到端问答 | 串联 retriever、LLM/baseline、Reader，统一返回 JSON | 是 | CLI 和 Web 共用 |
| `src/evaluate.py` | 评估脚本 | Recall@1/3/5、MRR、EM、字符级 F1、平均耗时 | 是 | 不含 faithfulness 等 LLM 评估 |
| `src/app_presenter.py` | UI 展示辅助 | evidence 编号、结构化答案分区 | 是 | 保障页面引用与 LLM prompt 一致 |
| `src/ui/theme.py` | UI 样式 | Streamlit 自定义 CSS、颜色、卡片、布局、sidebar 样式 | 是 | 只影响前端 |
| `src/ui/state.py` | UI 状态 | 初始化 `session_state`、历史、收藏、反馈、展开状态 | 是 | 防止 Streamlit rerun 丢状态 |
| `src/ui/sidebar.py` | UI 侧栏 | 主导航按钮、问答参数、设备/LLM/reranker 状态 | 是 | 主导航用 `st.button`，非 `radio` |
| `src/ui/pages.py` | UI 页面路由 | 智能问答、历史记录、知识库、统计、设置页面 | 是 | 页面切换不重新调用 LLM |
| `src/ui/renderers.py` | UI 渲染器 | 答案卡、证据卡、右侧统计卡片 | 是 | 展示 evidence、分数、引用 |
| `src/ui/components.py` | UI 通用组件 | source 标签、统计加载、空状态、安全文本 | 是 | 被多个页面复用 |
| `data/raw/中医问答系统.json` | 原始数据 | 老师提供的中医问答/文献数据 | 是 | 约 10.9 MB |
| `data/raw/classical_tcm_canon/classical_tcm_canon.json` | 原始数据 | 115 部中医古籍全文 | 是 | 约 34.7 MB |
| `data/raw/classical_tcm_canon/SOURCE_README.md` | 数据说明 | classical-tcm-canon 来源、schema、质量控制、限制 | 是 | 声明 115 works、约 9.4M 字符；本地 manifest 统计约 11.79M 字符 |
| `data/raw/classical_tcm_canon/import_manifest.json` | 导入清单 | 古籍导入时间、来源 revision、work family 分布 | 是 | `ship_tier_filter=all` |
| `data/raw/modern_tcm/modern_tcm_seed.json` | 原始数据 | 现代中医种子知识，方剂、药材、证候等 | 是 | 180 条 |
| `data/raw/public_medical/public_medical_safety_seed.json` | 原始数据 | 公共医疗安全提醒、红旗信号、就医提示 | 是 | 30 条 |
| `data/processed/documents.json` | 处理结果 | 清洗后的统一文档 | 是 | 当前 6206 篇 |
| `data/processed/chunks.json` | 处理结果 | 切块后的知识片段 | 是 | 当前 35666 个 chunk |
| `data/qa_samples/qa_samples.json` | 评估/训练候选 | 从 raw 中抽取出的 QA 标注 | 是 | 当前 18478 条；没有 `answer_start` |
| `data/qa_samples/evaluation_template.csv` | 评估模板 | 无样本时生成的人工评估模板 | 否 | 当前存在 |
| `vector_store/faiss_index/index.faiss` | 向量索引 | FAISS `IndexFlatIP` 索引 | 是 | 512 维 embedding |
| `vector_store/faiss_index/metadata.json` | 索引元数据 | 与 FAISS 向量顺序对齐的 chunk metadata | 是 | 当前 35666 条 |
| `vector_store/faiss_index/index_config.json` | 索引配置 | 记录 embedding 模型、维度、chunk 参数、构建时间 | 是 | 当前模型 `BAAI/bge-small-zh-v1.5` |
| `vector_store/faiss_index/bm25_index.pkl` | BM25 索引 | 持久化 BM25 倒排索引 | 是 | 与 metadata 数量一致时复用 |
| `models/reranker/bge-reranker-v2-m3/` | 模型目录 | 本地 BGE reranker 权重与 tokenizer | 是 | 包含 `model.safetensors` |
| `models/qa_reader/` | 模型目录 | 预留抽取式 QA Reader 模型目录 | 半核心 | 当前为空，仅 `.gitkeep` |
| `scripts/import_classical_tcm_canon.py` | 数据脚本 | 从 Hugging Face 下载并规范化古籍数据 | 是 | 需要网络 |
| `scripts/import_modern_seed_pack.py` | 数据脚本 | 校验并导入现代中医/安全种子库 | 是 | 避免重复导入合并版 |
| `scripts/backfill_source_types.py` | 维护脚本 | 为已有 documents/chunks/metadata 补齐 `source_type` | 辅助 | 一次性迁移用途 |
| `scripts/compare_llm_answers.py` | 验收脚本 | 固定 5 个问题对比 baseline 与 DeepSeek LLM | 辅助 | 生成 report_assets |
| `tests/` | 测试目录 | 数据处理、混合检索、索引、LLM、pipeline、种子库导入测试 | 是 | 当前 36 个测试通过 |
| `report_assets/` | 报告资产 | 阶段验收、LLM 对比、Top-5 检索结果、现代种子库导入报告 | 辅助 | 用于答辩/验收 |
| `logs/` | 日志目录 | 运行日志、Streamlit smoke 日志 | 辅助 | 不应提交敏感内容 |
| `tcm_modern_seed_pack/` | 数据包备份 | 现代中医与公共医疗安全种子库原始包 | 辅助 | 已导入到 `data/raw/`，此目录保留来源 |
| `.gitignore` | Git 配置 | 忽略缓存、日志、env、raw/processed/index/model 等大文件 | 是 | 当前工作区仍保留这些运行文件 |

## 疑似未使用文件或非核心运行产物

| 路径 | 判断 | 建议 |
| -- | -- | -- |
| `__pycache__/`、`src/**/__pycache__/`、`tests/__pycache__/` | Python 缓存文件，不是源码 | 可忽略，不应纳入最终提交 |
| `.pytest_cache/` | pytest 缓存 | 可忽略 |
| `evaluation_results_*.json` | 多次历史评估输出 | 可保留最近一次或统一移入 `report_assets/` |
| `logs/*.log` | 运行日志 | 答辩可保留关键日志，提交时避免泄露 API/路径 |
| `tcm_modern_seed_pack/rag_seed_corpus_modern_tcm_public_medical.json` | 合并版数据，当前导入脚本刻意不导入，避免重复 | 作为备份即可 |
| `models/qa_reader/` | Reader 模型目录为空 | 若要做 Reader-RAG，需要补入或训练 QA 模型 |

---

# 3. 当前项目使用的完整技术栈

## 3.1 编程语言与基础环境

| 项目 | 当前情况 | 证据路径或命令 |
| -- | -- | -- |
| 编程语言 | Python | 全项目 `.py` 文件 |
| 推荐版本 | README 推荐 Python 3.10 | `README.md` |
| 当前验证环境 | `imageprocessing` 环境为 Python 3.9.24 | `F:\applications\miniconda3\envs\imageprocessing\python.exe --version` |
| 包管理 | pip/Conda 混合 | `requirements.txt`、README 中 Conda 命令 |
| GPU/CUDA | 当前环境 PyTorch CUDA 可用，GPU 为 NVIDIA GeForce RTX 3060 Laptop GPU | 轻量检查命令输出：`torch 2.5.1`、`cuda True` |
| PyTorch | `torch>=2.1,<3`；当前为 2.5.1 | `requirements.txt`、环境检查 |
| Docker | 未发现 Dockerfile 或 docker-compose | 目录扫描 |
| pyproject/environment.yml | 未发现 | 目录扫描 |
| 日志 | Python logging，输出到 `logs/tcm_rag_qa.log` | `src/logger.py`、`src/config.py` |

注意：课程要求写 Python 3.10，但当前已验证环境是 Python 3.9.24。项目当前可以运行，但从规范角度建议后续统一到 Python 3.10，并在 README 中说明 `imageprocessing` 实际版本差异。

## 3.2 前端或交互界面

| 技术 | 当前是否使用 | 说明 | 对应文件 |
| -- | -- | -- | -- |
| Streamlit | 是 | 主要 Web 界面，三栏产品化页面，支持提问、参数设置、证据展示、历史、收藏、反馈 | `app.py`、`src/ui/*` |
| 命令行 CLI | 是 | `run_build_index.py` 构建索引，`run_qa.py` 单轮问答 | `run_build_index.py`、`run_qa.py` |
| Gradio | 否 | 未发现 | 无 |
| Flask/FastAPI 页面 | 否 | 未发现 HTTP API 服务 | 无 |
| Vue/React | 否 | 未发现前端工程 | 无 |
| Jupyter Notebook | 否 | 未发现 `.ipynb` | 无 |

用户在 Streamlit 中通过问题输入框输入问题，通过侧栏选择 Top-k、相似度阈值、检索范围、reranker 开关和回答模式，点击“生成答案”后看到结构化回答、引用编号、证据卡片和右侧检索统计。

## 3.3 后端服务

当前没有独立后端服务框架。没有发现 FastAPI、Flask、Django 或 uvicorn API 入口。后端逻辑是纯 Python 模块，由 Streamlit 或 CLI 直接调用。

| 类型 | 当前情况 |
| -- | -- |
| 服务框架 | 未发现 FastAPI/Flask/Django |
| API 路由 | 未发现 REST API 路径 |
| 核心后端入口 | `TCMQAPipeline.answer()` |
| 输入参数 | `question`、`mode`、`top_k`、`score_threshold`、`search_scope`、`use_reranker`、`answer_mode` |
| 输出格式 | Python dict / CLI JSON，字段包括 `question`、`answer`、`mode`、`evidence`、`latency`、`message`、`structured_answer`、`safety_notice`、`fallback_reason` |

## 3.4 数据处理技术

| 能力 | 当前实现 | 对应文件 | 备注 |
| -- | -- | -- | -- |
| 支持 TXT | 是 | `src/data_loader.py` | 每个 TXT 作为一篇文档 |
| 支持 CSV | 是 | `src/data_loader.py` | 使用 `csv.DictReader` |
| 支持 JSON | 是 | `src/data_loader.py` | 支持 list、`documents/data/records/items`、单对象、键值型文本 |
| 支持 JSONL | 是 | `src/data_loader.py` | 行级异常跳过 |
| 支持 DOCX/PDF | 否 | 未发现 | 如果要读中医书 PDF/DOCX，需要新增解析 |
| 字段标准化 | 是 | `src/data_loader.py` | 统一 `doc_id/title/content/source/source_type` |
| source_type 推断 | 是 | `src/source_router.py` | `teacher_qa/classical_tcm/modern_tcm/public_medical` |
| 文本清洗 | 是 | `src/preprocess.py` | 去空行、页码、多余空格、统一部分中文标点 |
| 去重 | 部分 | `src/retriever.py` | 检索结果按 content 和每 doc 最大 chunk 去重；数据入库没有全局去重 |
| 分词 | 是 | `src/bm25_retriever.py` | Jieba `lcut_for_search` 用于 BM25 |
| 繁简转换 | 否 | 未发现 | 古籍 README 提到源数据做过 QC，但本项目未做 OpenCC |
| 中医术语处理 | 部分 | `src/utils.py`、`src/bm25_retriever.py` | 有少量口语别名，如“头疼->头痛”；没有完整术语词库 |
| 长文本切分 | 是 | `src/splitter.py` | 默认 500 字、100 overlap，按段落/句末标点优先 |
| 训练/验证/测试划分 | 否 | 未发现正式 split | 只有 `qa_samples.json` 和评估抽样 |

## 3.5 模型相关技术

| 模型名称 | 用途 | 输入 | 输出 | 对应文件 | 是否已经训练/调用 |
| ---- | -- | -- | -- | ---- | --------- |
| `BAAI/bge-small-zh-v1.5` | 文档和查询 embedding | chunk 文本、用户问题 | 512 维归一化向量 | `src/build_index.py`、`src/retriever.py`、`vector_store/faiss_index/index_config.json` | 已调用；索引已构建 |
| FAISS `IndexFlatIP` | 向量近邻检索 | 查询 embedding | top candidates 和相似度 | `src/build_index.py`、`src/retriever.py` | 已构建并调用 |
| Jieba + BM25 | 关键词召回 | 查询词、chunk tokens | BM25 候选与分数 | `src/bm25_retriever.py` | 已构建并调用 |
| `BAAI/bge-reranker-v2-m3` | Cross-Encoder 精排 | question + candidate content | reranker_model_score / rerank_score | `src/reranker.py`、`models/reranker/bge-reranker-v2-m3/` | 本地模型已存在，可调用 |
| `deepseek-v4-flash` | LLM 综合回答 | Top-5 evidence + prompt | JSON 结构化回答 | `src/llm_generator.py`、`src/config.py` | 配置 API key 后调用；失败 fallback |
| Transformers QA pipeline | 抽取式 Reader | question + context | answer + confidence | `src/reader.py` | 接口已实现；本地 reader 权重未发现 |
| `RAGGenerator` 规则 baseline | 无 LLM 时兜底 | question + retrieved_docs | 抽取的相关句子 | `src/generator.py` | 已实现并被 fallback 使用 |
| 自定义神经网络 | 未发现 | - | - | - | 未实现 |
| 本地大模型 | 预留 `local` 模式 | - | - | `src/llm_generator.py` | 当前自动 fallback 到 baseline |

## 3.6 检索 / RAG 相关技术

| 模块 | 当前是否实现 | 实现方式 | 对应文件 | 完成度 | 问题 |
| -- | ------ | ---- | ---- | --- | -- |
| 文档切分 chunking | 已实现 | 500 字 chunk、100 overlap、优先句/段边界 | `src/splitter.py` | 较完整 | 未按章节/页码结构化切分 |
| Embedding | 已实现 | Sentence-Transformers，归一化向量 | `src/build_index.py` | 完整 | 模型切换后需重建索引 |
| 向量检索 | 已实现 | FAISS `IndexFlatIP` 余弦相似度 | `src/retriever.py` | 完整 | metadata 过滤只能先全量召回再过滤 |
| BM25 检索 | 已实现 | Jieba 搜索分词 + BM25 持久化倒排 | `src/bm25_retriever.py` | 较完整 | 无自定义中医词典 |
| Hybrid Retrieval | 已实现 | FAISS Top-30 + BM25 Top-30 合并，fallback_score 融合 | `src/retriever.py` | 较完整 | 融合权重是经验值 |
| Reranker | 已实现 | BGE Cross-Encoder，失败 fallback | `src/reranker.py` | 较完整 | 大模型精排耗时较高；未做批量缓存 |
| 数据源路由 | 已实现 | `source_type` 过滤与 routing_bonus | `src/source_router.py` | 较完整 | 路由规则较简单 |
| Query Rewrite | 未发现实现 | - | - | 未实现 | 只做少量口语词归一 |
| Query Decomposition | 未发现实现 | - | - | 未实现 | 复杂多跳问题可能弱 |
| HyDE | 未发现实现 | - | - | 未实现 | 无假设答案生成检索 |
| Evidence Gate | 部分实现 | LLM 校验引用、无有效引用 fallback；无结果拒答 | `src/llm_generator.py`、`src/pipeline.py` | 中等 | 没有独立证据质量分类器 |
| 引用来源 | 已实现 | evidence 包含 title/source/source_type/chunk_id/score | `src/pipeline.py`、`src/ui/renderers.py` | 较完整 | 缺页码、章节号 |
| 拒答机制 | 已实现一部分 | 无结果或证据不足返回“文献中未明确提及” | `src/generator.py`、`src/llm_generator.py` | 中等 | 缺基于阈值的严格可信度判别 |
| GraphRAG / 知识图谱 | 未发现实现 | - | - | 未实现 | 无实体关系图谱 |
| RAPTOR / 层级摘要 | 未发现实现 | - | - | 未实现 | 无层级摘要索引 |
| Agent 工具调用 | 未发现实现 | - | - | 未实现 | 非 Agentic RAG |

## 3.7 评估相关技术

当前项目有基础自动评估，但还没有完整的 LLM 事实性/引用支持评估体系。

| 指标或能力 | 当前是否有 | 对应文件 | 说明 |
| -- | -- | -- | -- |
| Recall@1/3/5 | 有 | `src/evaluate.py` | 基于 `relevant_doc_id/chunk_id/source` |
| MRR | 有 | `src/evaluate.py` | 检索相关文档排名倒数 |
| EM | 有 | `src/evaluate.py` | 归一化字符串完全匹配 |
| 字符级 F1 | 有 | `src/evaluate.py` | 中文字符 Counter overlap |
| 平均耗时 | 有 | `src/evaluate.py` | 端到端 baseline 评估耗时 |
| Accuracy | 部分 | 阶段要求里有 reranker Top-1 accuracy，但当前正式脚本未单独输出 | 可补充 |
| Loss 曲线 | 无 | - | 因为没有训练流程 |
| Faithfulness | 无 | - | 未做 LLM groundedness 自动评估 |
| Answer Relevance | 无 | - | 未做语义相关评估 |
| Context Precision | 无 | - | 未做 RAGAS 风格评估 |
| 人工评估 | 部分 | `data/qa_samples/evaluation_template.csv`、报告资产 | 有模板和阶段报告，但未形成正式人工标注结果表 |
| 测试样例集 | 有 | `data/qa_samples/qa_samples.json`、`tests/` | QA 样本 18478 条；pytest 36 个测试通过 |

运行评估：

```powershell
cd E:\hsia_file\dsx\week16实训1\tcm_rag_qa
python -m src.evaluate --max_samples 200
```

当前已存在多个历史结果文件：`evaluation_results.json`、`evaluation_results_hybrid_sample200.json`、`evaluation_results_quality_patch_sample200.json` 等。它们是历史运行产物，不等同于自动每次实时更新的最终报告。

---

# 4. 当前系统每个部分是怎么做的

## 4.1 数据输入

输入数据主要位于 `data/raw/`。当前实际数据包括：

| 数据源 | 文件 | 当前数量 | 主要内容 |
| -- | -- | --: | -- |
| 老师问答数据 | `data/raw/中医问答系统.json` | processed 后约 5881 篇文档、6065 chunk | 中医问答、症状、方药、证候说明 |
| 古籍数据 | `data/raw/classical_tcm_canon/classical_tcm_canon.json` | 115 部古籍、29391 chunk | 伤寒论、金匮要略、黄帝内经、温病、难经等 |
| 现代中医种子库 | `data/raw/modern_tcm/modern_tcm_seed.json` | 180 条、180 chunk | 方剂、中药、证候、症状等现代解释 |
| 公共医疗安全资料 | `data/raw/public_medical/public_medical_safety_seed.json` | 30 条、30 chunk | 红旗信号、安全提醒、就医提示 |

清洗后的统一文档在 `data/processed/documents.json`，当前统计：

- 文档总数：6206
- `classical_tcm`：115
- `teacher_qa`：5881
- `modern_tcm`：180
- `public_medical`：30

切块后在 `data/processed/chunks.json`，当前统计：

- chunk 总数：35666
- `classical_tcm`：29391
- `teacher_qa`：6065
- `modern_tcm`：180
- `public_medical`：30

统一文档样例：

```json
{
  "doc_id": "modern_tcm_0001",
  "title": "四君子汤",
  "content": "四君子汤为常见中医方剂。组成：人参、白术、茯苓、甘草。功效：益气健脾。常用于文献中描述的脾胃气虚证...",
  "source": "https://www.srmyy.com/zykp/index.php?a=show&id=208&m=pharmacy",
  "source_type": "modern_tcm"
}
```

古籍样例：

```json
{
  "doc_id": "canon-伤寒论-0075",
  "title": "伤寒论｜重订通俗伤寒论｜清·俞根",
  "content": "重订通俗伤寒论清俞根撰，近代徐荣斋重订...",
  "source": "https://huggingface.co/datasets/wangekxy/classical-tcm-canon#record=canon-伤寒论-0075",
  "source_type": "classical_tcm"
}
```

QA 样本位于 `data/qa_samples/qa_samples.json`，当前 18478 条，字段包括：

```json
{
  "sample_id": "1240_qa_0001",
  "question": "什么类型的胆囊结石可不作治疗？",
  "answer": "无症状胆囊结",
  "relevant_doc_id": "1240",
  "relevant_source": "中医问答系统.json",
  "context": "胆石症的治疗应区别不同情况分别处理，无症状胆囊结石可不作治疗...",
  "answer_in_context": true
}
```

这些 QA 样本有 `question/context/answer`，适合做抽取式阅读理解训练的基础材料，但缺少标准 SQuAD 风格 `answer_start`。如果要训练 Reader，需要自动或人工定位 answer 在 context 中的起始位置，并处理无法精确匹配的样本。

## 4.2 数据预处理

数据预处理流程：

```text
data/raw/*
  -> load_documents()
  -> preprocess_documents()
  -> split_documents()
  -> data/processed/documents.json
  -> data/processed/chunks.json
```

主要清洗规则在 `src/preprocess.py`：

- 处理 `\r\n`、`\n`、`\t`、全角空格；
- 去掉首尾多余引号；
- 英文逗号、冒号、分号、括号、问号、叹号转为中文标点；
- 去除空行；
- 删除独立页码行，如 `1`、`第 1 页`、`- 2 -`；
- 合并连续重复标点；
- 保留原始段落顺序和中医术语。

当前没有做：

- 繁简转换；
- 古汉语白话翻译；
- 中医术语标准化；
- 方剂/药材别名系统归一；
- 章节、卷、页码结构化；
- 训练集/验证集/测试集严格划分。

文本长度处理主要发生在 `src/splitter.py`，按字符级 chunk_size 切分，不是 tokenizer 级截断。Embedding 阶段由 Sentence-Transformers 自己做 tokenization。

数据泄露风险：`qa_samples.json` 是从原始数据中抽取的 QA 标注，而同一数据也进入了索引。因此如果用这些 QA 样本评估检索或答案生成，属于“同库检索评估”，可以评估系统是否能找到原文，但不能证明模型对未见数据的泛化能力。如果未来训练 Reader，必须拆分 train/dev/test，并确保测试问题对应文档不泄露到训练或调参流程中。

## 4.3 阅读理解模型训练

当前未发现阅读理解模型训练流程。

具体结论：

- 没有 `train.py`、`trainer.py`、LoRA 脚本或 HuggingFace Trainer 训练代码；
- `models/qa_reader/` 目录为空；
- `src/reader.py` 只实现了 Transformers `pipeline("question-answering")` 的推理包装；
- `data/qa_samples/qa_samples.json` 有 `question/context/answer`，但没有 `answer_start`；
- 没有 batch size、learning rate、epoch、optimizer、max sequence length 等训练参数；
- 没有 Reader 模型保存产物；
- Reader 模式当前依赖外部可用 QA 模型或本地放入模型权重。

因此，当前项目不能称为“已经训练了阅读理解模型”。它更像是“Hybrid RAG 系统 + 可插拔 Reader 接口”。若要满足实训题目中“设计对应的阅读理解模型并训练”的要求，需要新增 Reader 微调流程。

## 4.4 检索模块

检索模块是当前项目最完整的部分。

流程如下：

```text
用户问题
  -> FAISS 向量召回 Top-30
  -> BM25 关键词召回 Top-30
  -> 按 chunk_id 合并候选
  -> 计算 fallback_score
  -> 取 reranker_candidate_k
  -> BGE reranker 精排
  -> 内容去重 + 每篇文档最多 2 个 chunk
  -> 返回 Top-k evidence
```

检索对象是 `vector_store/faiss_index/metadata.json` 中的 chunk。每个 chunk 包含：

- `doc_id`
- `chunk_id`
- `title`
- `content`
- `source`
- `source_type`

检索输出还会补充分数字段：

- `vector_score`
- `bm25_score`
- `lexical_score`
- `fusion_score`
- `routing_bonus`
- `fallback_score`
- `reranker_model_score`
- `rerank_score`
- `reranker_used`

当前没有页码、章节、卷号字段。古籍 title 中保留了书名、版本、作者、朝代，但 chunk metadata 没有把这些拆成结构化字段。

## 4.5 答案生成 / 答案抽取

当前有三种回答路径：

1. **LLM 综合回答**
   - 文件：`src/llm_generator.py`
   - 输入：用户问题 + reranker Top-5 evidence
   - 调用：DeepSeek OpenAI-compatible `/chat/completions`
   - 输出：结构化 JSON，再由程序组合成自然语言答案
   - 特点：按问题类型输出不同结构；严格要求只能依据 evidence；校验引用编号；医疗问题补安全提醒

2. **baseline 文献句子回答**
   - 文件：`src/generator.py`
   - 输入：用户问题 + Top docs
   - 方法：按问题意图、词项重合、文档分数、句子特征，从检索片段中抽取 1 个最相关句子
   - 输出：抽取句子 + evidence
   - 特点：稳定、无需 API，但表达能力和综合能力弱

3. **Reader 抽取式阅读理解**
   - 文件：`src/reader.py`
   - 输入：question + context
   - 方法：Transformers QA pipeline
   - 输出：answer + confidence
   - 当前状态：接口存在，但未发现本地有效 QA 模型，属于可选功能

统一输出由 `src/pipeline.py` 组织，典型 JSON 字段：

```json
{
  "question": "...",
  "answer": "...",
  "mode": "rag",
  "evidence": [
    {
      "content": "...",
      "title": "...",
      "source": "...",
      "source_type": "teacher_qa",
      "score": 0.73,
      "bm25_score": 12.58,
      "rerank_score": 0.93,
      "chunk_id": "650_chunk_0001"
    }
  ],
  "latency": 6.06,
  "message": "",
  "answer_mode_requested": "api",
  "answer_mode_used": "api",
  "structured_answer": {},
  "safety_notice": "",
  "fallback_reason": ""
}
```

## 4.6 证据引用与可解释性

当前系统能输出：

| 能力 | 是否支持 | 说明 |
| -- | -- | -- |
| 文献来源 | 支持 | `source` 字段 |
| 文档名/标题 | 支持 | `title` 字段 |
| 原文片段 | 支持 | `content` 字段 |
| source_type | 支持 | `teacher_qa/classical_tcm/modern_tcm/public_medical` |
| chunk_id | 支持 | 可追溯到索引片段 |
| 相似度分数 | 支持 | `vector_score` |
| BM25 分数 | 支持 | `bm25_score` |
| reranker 分数 | 支持 | `rerank_score`、`reranker_model_score` |
| 模型置信度 | Reader 支持 | Reader 模式返回 confidence；LLM 不返回概率置信度 |
| 页码 | 不支持 | 原始数据没有统一页码 |
| 章节/卷 | 不支持结构化字段 | 古籍正文里有卷/章节文本，但 metadata 未结构化 |
| 为什么给出答案 | 部分支持 | LLM 输出依据解释；baseline 主要靠 evidence 展示 |
| 引用编号一致性 | 支持 | `LLMGenerator.prepare_evidence()` 和 `app_presenter.evidence_display_items()` |

## 4.7 用户界面与运行流程

安装依赖：

```powershell
conda activate imageprocessing
cd /d E:\hsia_file\dsx\week16实训1\tcm_rag_qa
pip install -r requirements.txt
```

新增或修改数据后构建索引：

```powershell
python run_build_index.py
```

命令行问答：

```powershell
python run_qa.py --question "四君子汤主要治疗什么证候？" --answer_mode baseline
```

DeepSeek API 模式：

```powershell
set LLM_API_KEY=你的 DeepSeek API Key
set LLM_MODE=api
python run_qa.py --question "我头痛还恶心可能是什么问题？" --answer_mode api
```

启动 Web 页面：

```powershell
streamlit run app.py
```

当前工作区已经有 `vector_store/faiss_index/index.faiss`，所以不新增数据时可以直接启动页面。若索引文件缺失，`app.py` 会提示先运行 `python run_build_index.py`。

---

# 5. 项目和实训要求的对应关系

| 实训要求 | 当前是否满足 | 当前实现依据 | 不足之处 | 建议补充 |
| ---- | ------ | ------ | ---- | ---- |
| 1. 根据中医文献数据集的原始数据，将不同来源、不同格式的文本数据处理为统一维度的数据 | 基本满足 | `src/data_loader.py` 支持 TXT/CSV/JSON/JSONL；统一 `doc_id/title/content/source/source_type`；`data/processed/documents.json` 当前 6206 篇 | 不支持 PDF/DOCX；原始老师数据、古籍、现代 seed 字段复杂程度不同；没有全局去重 | 增加 PDF/DOCX 解析；补充数据质量报告；对重复方剂/术语做归并 |
| 2. 中医文献文本篇幅较长，且包含大量专业术语、古汉语表达和复杂语义关系，需要对文本特征进行处理 | 部分满足 | `src/preprocess.py` 清洗；`src/splitter.py` 长文本切块；`src/utils.py` 少量口语别名；`source_type` 路由区分古籍/现代资料 | 古汉语没有白话解释；没有中医术语词典、同义词库、繁简转换、章节结构化；复杂语义关系未显式建模 | 增加中医术语表、方剂/药材别名归一、OpenCC、古籍现代解释字段、章节 metadata |
| 3. 设计对应的阅读理解模型，对中医文献数据进行训练，实现对问题与篇章语义关系的建模 | 未满足严格要求 | `src/reader.py` 仅有 QA pipeline 推理接口；`data/qa_samples/qa_samples.json` 可作为训练基础 | 没有训练脚本、训练参数、loss、保存模型；没有 `answer_start`；没有 train/dev/test 划分 | 新增 Reader 微调：如 `hfl/chinese-roberta-wwm-ext` 或 `uer/roberta-base-chinese-extractive-qa`，构造 SQuAD 格式，训练并保存到 `models/qa_reader/` |
| 4. 模型训练完成后，对输入问题和相关文献内容进行预测，输出准确答案 | 部分满足 | 当前通过 Hybrid RAG + DeepSeek API/baseline/可选 Reader 输出答案；CLI/Web 可用 | “模型训练完成后”这一点没有；准确性依赖检索和 LLM，不是本地训练 Reader 的预测 | 保留 RAG 系统，同时补充 Reader 训练与推理对照实验 |

结论：当前项目在工程完整度、RAG 检索、界面展示方面已经超过普通实训基础要求；但如果老师严格要求“阅读理解模型训练”，当前缺口是 Reader 微调训练与标准阅读理解数据格式。

---

# 6. 当前项目的优点

1. **工程结构清晰**  
   `src/` 下按数据加载、清洗、切块、索引、检索、生成、Reader、评估、UI 分层，入口脚本清楚。

2. **RAG 链路完整**  
   已实现从 raw 数据到 processed documents/chunks，再到 FAISS/BM25 索引、混合检索、reranker、LLM/baseline 回答、证据引用的完整流程。

3. **检索能力较强**  
   同时使用向量检索和 BM25，兼顾语义召回与精确术语匹配；BGE reranker 进一步提升 Top-k 相关性。

4. **数据源路由符合场景**  
   `source_type` 能区分老师问答、古籍、现代中医、公共医疗安全资料；第一人称医疗咨询会偏向现代/老师/安全资料，避免古籍直接指导现实就医。

5. **LLM 安全约束较明确**  
   `llm_generator.py` 要求只依据 evidence，校验 JSON、引用编号、具体剂量，医疗问题补充安全提醒，API 失败自动 fallback。

6. **界面已经可演示**  
   Streamlit 页面支持问答、历史记录、知识库、统计、设置、复制、收藏、反馈、证据展开等交互。

7. **有基础评估与测试**  
   `src/evaluate.py` 支持 Recall@K、MRR、EM、字符级 F1；`tests/` 覆盖数据处理、混合检索、LLM fallback、pipeline 等关键路径。

8. **可扩展性较好**  
   Reader、local LLM、现代资料、古籍白话解释、更多评估指标都已有接口或目录基础，适合继续迭代。

---

# 7. 当前项目的主要问题和缺口

## 7.1 任务贴合度问题

- 当前项目确实在做“中医文献问答”，并且回答受本地文献库约束，不是普通聊天机器人。
- 但从“阅读理解模型训练”角度看，当前不是真正完整的传统阅读理解训练项目。
- 当前主线是 Hybrid RAG：检索 evidence，再由 LLM 或 baseline 生成/抽取答案。
- Reader 模式存在，但没有本地训练好的 Reader 模型，不能作为项目核心成果单独支撑“模型训练完成后预测答案”。

## 7.2 数据问题

- `qa_samples.json` 有 18478 条 QA 样本，但没有 `answer_start`。
- QA 样本来自同一知识库，评估时存在同库检索偏高的问题。
- 没有明确 train/dev/test 划分。
- 古籍数据量大，但古汉语、异体字、注释体例没有进一步规范。
- 现代中医种子库只有 180 条，公共医疗安全 30 条，作为演示足够，但离正式现代医学/中医知识库还少。
- `modern_tcm_seed.json` 的 `authority_level` 标记显示部分为人工整理、待专家复核，不应在正式场景中直接当作权威结论。

## 7.3 模型问题

- 没有真正训练 Reader。
- 没有训练参数、loss 曲线、模型保存、验证集指标。
- `models/qa_reader/` 为空，Reader 模式依赖外部模型。
- LLM 是 API 调用，不是本地微调模型。
- reranker 是直接加载预训练模型，没有针对中医数据微调。
- 缺少对比实验，例如：FAISS only vs BM25 only vs Hybrid vs Hybrid+Reranker vs LLM。

## 7.4 RAG 问题

- 已有 FAISS、BM25、Hybrid、reranker、引用来源和 fallback，比普通 RAG 完整。
- 但没有 Query Rewrite、Query Decomposition、HyDE、GraphRAG、RAPTOR。
- Evidence Gate 只是规则/校验层，没有独立证据充分性评分模型。
- LLM 可能仍会在 evidence 支持不足时给出过度概括，虽然有引用校验和安全提醒。
- `score_threshold` 只主要作用于向量召回，最终证据质量还需要更强的阈值策略。
- 缺少对“引用支持率”的自动或人工评估闭环。

## 7.5 工程问题

- README 推荐 Python 3.10，但当前验证环境是 Python 3.9.24；建议统一。
- 没有 Docker 或 `environment.yml`，复现环境主要靠 `requirements.txt`。
- `.gitignore` 忽略 data/raw、processed、index、models，但当前 workspace 有这些文件；如果交付给别人，需要说明如何获得数据和模型。
- DeepSeek API key 需要环境变量；如果用户写入代码会有泄露风险。
- 没有后端 API 服务，若要做正式产品，需要 FastAPI 层或服务化部署。
- Streamlit UI 可演示，但不是生产级前后端分离架构。

---

# 8. 推荐我下一步怎么改

## 8.1 必须修改

| 优先级 | 修改点 | 为什么要改 | 涉及文件 | 建议实现方式 | 预计难度 |
| --- | --- | ----- | ---- | ------ | ---- |
| 必须 | 补充 Reader 微调训练流程 | 实训要求明确提到“设计阅读理解模型并训练” | 新增 `train_reader.py`、`src/reader_dataset.py`、`models/qa_reader/` | 将 `qa_samples.json` 转为 SQuAD 格式，自动计算 `answer_start`，用中文 RoBERTa/MacBERT QA 模型微调 | 中 |
| 必须 | 划分 train/dev/test | 避免同库评估过高，满足实验规范 | `data/qa_samples/`、新增脚本 | 按 doc_id 或 source 分组划分，避免同文档泄露 | 中 |
| 必须 | 写一份实验结果报告 | 课程验收需要证明效果 | `report_assets/`、README | 报告 baseline、Reader、RAG、Hybrid+reranker、LLM 的对比指标 | 中 |

## 8.2 强烈建议修改

| 优先级 | 修改点 | 为什么要改 | 涉及文件 | 建议实现方式 | 预计难度 |
| --- | --- | ----- | ---- | ------ | ---- |
| 强烈建议 | 增加中医术语/别名词表 | 提升 BM25 和口语问题召回 | `src/utils.py`、`src/bm25_retriever.py`、新增 `data/resources/terms.json` | 加入方剂、药材、证候、症状同义词和 Jieba 自定义词典 | 中 |
| 强烈建议 | 增加古籍现代解释字段 | 古籍原文直接回答用户体验差 | `data/raw/classical_tcm_canon/`、`src/data_loader.py` | 先人工/半自动做 20-50 条 `modern_explanation`，检索时拼接双字段 | 中 |
| 强烈建议 | 增加证据质量评估 | 降低 LLM 基于弱证据回答 | `src/pipeline.py`、`src/llm_generator.py` | 根据 rerank_score、source_type、引用覆盖率做 evidence gate | 中 |
| 强烈建议 | 正式化人工评估集 | 证明系统质量 | `data/qa_samples/`、`src/evaluate.py` | 老师 QA、古籍解释、现代口语咨询各 30-100 条 | 中 |
| 强烈建议 | 统一 Python 环境 | 减少答辩时环境问题 | `README.md`、新增 `environment.yml` | 固定 Python 3.10、CUDA/PyTorch 安装说明 | 低 |

## 8.3 有时间再做

| 优先级 | 修改点 | 为什么要改 | 涉及文件 | 建议实现方式 | 预计难度 |
| --- | --- | ----- | ---- | ------ | ---- |
| 有时间 | Query Rewrite | 口语问题、错别字、别名更稳 | 新增 `src/query_rewriter.py` | 用规则 + LLM 改写，保留原问题并行检索 | 中 |
| 有时间 | Reranker 微调 | 中医领域排序更准 | 新增训练脚本 | 构造正负样本微调 BGE reranker | 高 |
| 有时间 | FastAPI 服务化 | 正式产品部署需要 | 新增 `server.py` | 暴露 `/qa`、`/search`、`/health` | 中 |
| 有时间 | GraphRAG/知识图谱 | 方剂-药材-证候关系可解释 | 新增图谱构建模块 | 抽取实体关系，辅助检索 | 高 |
| 有时间 | RAGAS/Faithfulness 评估 | 衡量 LLM 幻觉与引用支持 | `src/evaluate.py` 扩展 | 加人工标注或 LLM judge，但注意成本 | 中 |

---

# 9. 如果要升级成优秀版，推荐架构是什么

目标架构：Hybrid Reader-RAG。

```text
当前已有：
- 多源数据加载：teacher_qa、classical_tcm、modern_tcm、public_medical
- 文本清洗和长文本切块
- `source_type` 数据源路由
- FAISS 向量检索
- BM25 关键词检索
- Hybrid Retrieval
- BGE reranker 精排
- DeepSeek API LLM 结构化生成
- baseline 句子抽取 fallback
- 可选 Reader 推理接口
- evidence 引用、分数、来源展示
- 安全提醒和拒答/fallback 机制
- Streamlit 可视化页面
- 基础 Recall@K/MRR/EM/F1 评估

当前缺失：
- 阅读理解 Reader 微调训练流程
- SQuAD 风格 `answer_start` 数据构造
- train/dev/test 数据划分
- Reader 模型权重和训练指标
- 中医术语归一化与专业词典
- 古籍白话解释数据结构的规模化落地
- 证据质量阈值/引用支持率评估
- Query Rewrite、Query Decomposition、HyDE
- GraphRAG、RAPTOR、Agentic 工具调用
- 正式服务化 API 和可复现环境文件

最小改动路线：
1. 从 `qa_samples.json` 中筛选 `answer_in_context=true` 的样本。
2. 自动查找 `answer_start = context.find(answer)`，构造 SQuAD 格式。
3. 按 `doc_id` 分组切分 train/dev/test。
4. 新增 `train_reader.py`，微调一个中文 QA 模型，保存到 `models/qa_reader/`。
5. 修改 README 和报告，展示 Reader 与 RAG baseline 的对比。
6. 在 `pipeline.py` 保持当前 RAG 主线不变，把 Reader 作为“抽取式答案候选”加入对比。

推荐最终路线：
1. 数据层：多源文献 + 现代资料 + 安全资料 + 术语词典 + 古籍现代解释。
2. 检索层：BM25 + BGE embedding + Hybrid fusion + BGE reranker。
3. Reader 层：本地中文 QA Reader 抽取候选答案，输出 confidence 和 answer span。
4. LLM 层：只负责整合 Reader 答案和 evidence，不直接脱离证据发挥。
5. 安全层：医疗咨询强制安全提醒，低 evidence/低 reader confidence 拒答。
6. 评估层：Recall@K、MRR、Reader EM/F1、LLM 字符 F1、引用支持率、人工准确率。
7. 展示层：Streamlit 演示 + 可选 FastAPI 接口。
```

---

# 10. 最终结论

当前项目完成度约为 **75%～80%**。如果按普通课程项目看，它已经是合格偏优秀的中医文献 RAG 问答系统；如果按题目中“阅读理解模型训练”的严格要求看，它还缺 Reader 训练这一关键环节，因此暂时不能称为完整高分版 Reader-RAG。最应该先补的 3 个东西是：第一，构造 SQuAD 格式数据并训练/保存抽取式 Reader；第二，建立 train/dev/test 和人工评估集，输出可复现实验指标；第三，补充中医术语归一化与古籍白话解释，提升数据层质量。

不建议推倒重构。当前项目的目录结构、数据处理、混合检索、reranker、LLM fallback、引用链路和 Streamlit 页面都值得保留。建议在现有架构上继续增量完善：保留 `data_loader/preprocess/splitter/retriever/reranker/llm_generator/pipeline/ui`，新增 Reader 训练和评估闭环即可。这样既能满足课程“阅读理解中医文献”的要求，又能保持已经完成的 Hybrid RAG 高级功能。

---

# 11. 2026-06-16 Reader 微调闭环补充记录

本报告生成后，项目已补充抽取式 Reader 阅读理解模型微调闭环代码，但尚未执行长时间训练，`models/qa_reader/` 仍需用户手动训练后才会出现有效权重。

新增能力：

- `src/reader_dataset.py`：从 `data/qa_samples/qa_samples.json` 构造 SQuAD 风格 Reader 数据，自动计算 `answer_start`，按 `doc_id` 分组划分 train/dev/test。
- `scripts/prepare_reader_data.py`：生成 `data/reader/train.json`、`dev.json`、`test.json` 和 `reader_data_stats.json`。
- `train_reader.py`：基于 HuggingFace `AutoModelForQuestionAnswering` 和 `Trainer` 微调中文抽取式 Reader，默认 `hfl/chinese-macbert-base`。
- `predict_reader.py`：单条 `question + context` 抽取式预测入口。
- `evaluate_reader.py`：Reader 专项 EM、字符级 F1、平均耗时和错误样例评估。
- `src/reader.py`：优先加载本地 `models/qa_reader/`，缺模型时返回结构化错误，不影响 RAG。
- `src/pipeline.py`：Hybrid RAG 检索 Top-k evidence 后调用 Reader 抽取 span，并在结果中返回 `reader_answer`、`reader_confidence`、`reader_source_chunk_id` 等字段。
- `src/llm_generator.py`：LLM prompt 可接收 Reader 抽取结果，要求优先核对 Reader 答案与 evidence。
- `src/ui/renderers.py`：Streamlit 答案卡展示 Reader 状态、抽取答案、置信度和来源。

当前 Reader 数据构造结果：

```json
{
  "raw_sample_count": 18478,
  "answer_in_context_count": 18458,
  "matched_answer_start_count": 18458,
  "filtered_count": 20,
  "train_count": 14768,
  "dev_count": 1847,
  "test_count": 1843
}
```

推荐后续命令：

```powershell
python scripts/prepare_reader_data.py
python train_reader.py --epochs 2 --batch_size 4
python evaluate_reader.py --model_dir models/qa_reader --test_file data/reader/test.json
streamlit run app.py
```

更新后的判断：项目已经具备 Hybrid Reader-RAG 的工程闭环代码。当前主要缺口从“没有 Reader 训练流程”变为“尚未实际完成 Reader 训练、评估与实验报告截图”。训练完成并记录 Reader EM/F1 后，项目完成度可提升到约 85%～90%。

---

# 12. 2026-06-16 Reader 评估优化与 v2 数据集补充记录

Reader 已完成第一轮训练和专项评估。严格测试结果如下：

```text
测试集样本数：1843
EM：0.10255
normalized_EM：0.113402
contains_match：0.728703
字符级 Precision：0.808424
字符级 Recall：0.353961
字符级 F1：0.424988
平均预测耗时：0.067688 秒/条
```

解释：Reader 的 Precision 较高、Recall 较低，说明它经常能抽到正确核心短片段，但覆盖不完整。大量错误不是完全语义错误，而是边界偏窄、长答案被截短或 EM 过严导致。

新增评估输出：

- `report_assets/reader_eval/error_type_summary.json`
- `report_assets/reader_eval/error_type_examples.json`
- `report_assets/reader_eval/error_analysis_report.md`
- `report_assets/reader_eval/question_type_metrics.json`
- `report_assets/reader_eval/answer_length_metrics.json`
- `report_assets/reader_eval/confidence_bucket_metrics.json`

关键错误类型：

```text
long_answer_truncated：717 条
possibly_correct_but_em_mismatch：320 条
boundary_too_narrow_partial_correct：202 条
invalid_or_too_short：146 条
semantic_drift_or_wrong：124 条
boundary_too_wide_semantically_correct：76 条
partial_or_boundary_error：49 条
```

答案长度分层显示，短答案效果显著更好：

```text
short: F1 0.737612, normalized_EM 0.368607
medium: F1 0.318496, normalized_EM 0.0
long: F1 0.125156, normalized_EM 0.0
```

Confidence 分桶显示，`confidence >= 0.15` 的样本质量明显更高：

```text
confidence >= 0.15: F1 0.724411, contains_match 0.922727
0.05 <= confidence < 0.15: F1 0.487445
0.01 <= confidence < 0.05: F1 0.404365
confidence < 0.01: F1 0.281355
```

因此 Pipeline 已加入 Reader 状态分档：

```text
high_confidence: confidence >= 0.15
weak_candidate: 0.01 <= confidence < 0.15
hidden_or_reference_only: confidence < 0.01 或无效极短答案
```

短答案 Reader v2 数据集已生成：

```text
data/reader_short/train.json: 8654 条
data/reader_short/dev.json: 1112 条
data/reader_short/test.json: 1052 条
data/reader_long_or_generative/: 7584 条
```

当前第一版 Reader 在 `reader_short/test.json` 上的结果：

```text
EM：0.153042
normalized_EM：0.170152
contains_match：0.750951
字符级 F1：0.504675
```

结论：建议使用 `data/reader_short` 重新训练 Reader v2，并在系统中保持“Reader 辅助抽取 + LLM 基于 evidence 总结”的定位。推荐命令：

```powershell
python train_reader.py --data_dir data/reader_short --output_dir models/qa_reader_short --epochs 2 --batch_size 4
```
