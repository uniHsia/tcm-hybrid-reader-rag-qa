# 现代中医与安全资料种子知识库

生成日期：2026-06-15

## 文件说明
- modern_tcm_seed.json：现代中医结构化资料，共 180 条，source_type = modern_tcm。
- public_medical_safety_seed.json：现代医学安全提醒资料，共 30 条，source_type = public_medical。
- rag_seed_corpus_modern_tcm_public_medical.json：合并版，共 210 条。
- dataset_summary.csv：条目摘要。

## 推荐放置路径
```text
data/raw/modern_tcm/modern_tcm_seed.json
data/raw/public_medical/public_medical_safety_seed.json
```

放入后运行：
```powershell
python run_build_index.py
streamlit run app.py
```

## 注意事项
1. 本数据用于课程项目、RAG 检索增强和中医文献知识解释，不构成诊断、处方或用药建议。
2. 对第一人称症状问题，系统应优先检索 public_medical 与 modern_tcm，并添加安全提醒。
3. 涉及方药、剂量、孕妇、儿童、老人、慢病患者时，应提示咨询专业医生。
4. 该种子库为人工整理版，适合提高课程 Demo 的现代资料覆盖；若用于正式产品，应由中医药专业人员复核。
