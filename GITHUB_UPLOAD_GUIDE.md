# GitHub 上传说明

本目录是用于上传 GitHub 的干净发布版，来源于原项目 `tcm_rag_qa`。

## 1. 本发布目录包含什么

已保留：

- 核心代码：`src/`、`scripts/`、`tests/`
- Web 入口：`app.py`
- CLI 脚本：`run_build_index.py`、`run_qa.py`
- Reader 训练/预测/评估脚本：`train_reader.py`、`predict_reader.py`、`evaluate_reader.py`
- 原始数据与处理数据：`data/`
- FAISS/BM25 索引：`vector_store/faiss_index/`
- 报告和截图：`reports/`、`report_assets/`
- 项目说明：`README.md`、`MODULE_GUIDE.md`
- 依赖文件：`requirements.txt`

已排除：

- `models/`
- 训练 checkpoint
- `.safetensors` / `.bin` / `.pt` / `.pth`
- 日志、缓存、虚拟环境
- 真实 API Key

## 2. 为什么不上传 models

模型文件体积很大，例如 reranker 模型和 Reader checkpoint 通常是数百 MB 到数 GB。GitHub 普通仓库不适合直接保存这些文件，上传慢，也容易触发单文件 100MB 限制。

模型可以按 README 重新下载或重新训练：

```cmd
python train_reader.py --data_dir data\reader_short --output_dir models\qa_reader_macbert_short --epochs 2 --batch_size 4
```

如果需要 reranker，可按 README 指定本地路径或允许下载。

## 3. DeepSeek API Key

发布目录已经移除硬编码 API Key。运行 LLM 模式前请使用环境变量：

```cmd
set LLM_API_KEY=你的 DeepSeek API Key
set LLM_MODE=api
```

不要把真实 Key 写入代码、README、报告或 GitHub。

## 4. 上传 GitHub 命令

进入本目录：

```cmd
cd /d E:\hsia_file\dsx\week16实训1\tcm_rag_qa_github_release
```

初始化 Git：

```cmd
git init
git add .
git commit -m "Initial commit: TCM Hybrid Reader-RAG QA system"
```

关联你已经创建好的 GitHub 仓库：

```cmd
git remote add origin https://github.com/你的用户名/你的仓库名.git
git branch -M main
git push -u origin main
```

## 5. 如果 GitHub 提示文件过大

当前发布目录没有超过 100MB 的单文件，理论上普通 GitHub 仓库可以上传。

如果后续你又加入大模型或大索引，建议使用 Git LFS：

```cmd
git lfs install
git lfs track "*.safetensors"
git lfs track "*.bin"
git lfs track "*.pt"
git lfs track "*.pth"
git lfs track "*.faiss"
git add .gitattributes
git commit -m "Configure Git LFS"
```

## 6. 克隆后如何运行

安装依赖：

```cmd
pip install -r requirements.txt
```

如果 FAISS 索引已上传，可直接运行：

```cmd
streamlit run app.py
```

如果索引丢失或需要重建：

```cmd
python run_build_index.py
```

如果需要重新训练 Reader：

```cmd
python scripts\prepare_reader_data.py
python scripts\prepare_reader_short_data.py
python train_reader.py --data_dir data\reader_short --output_dir models\qa_reader_macbert_short --epochs 2 --batch_size 4
```

