# 报告生成总结

生成时间：2026-06-17 11:24:29

## 1. 已生成文件

- `reports/创新实践高级实训_中医文献问答系统_实验报告.md`
- `reports/智能2304-202321156089-夏立蕙-创新实践高级实训_中医文献问答系统_实验报告.docx`
- `reports/report_generation_summary.md`

## 2. 报告使用的数据源

- `data/processed/chunks.json`
- `data/qa_samples/qa_samples.json`
- `data/reader/reader_data_stats.json`
- `data/reader_short/reader_short_stats.json`
- `vector_store/faiss_index/index_config.json`
- `report_assets/reader_eval/*.json`
- `report_assets/reader_eval_short_v2/*.json`
- `report_assets/reader_eval_macbert_short/*.json`
- `report_assets/reader_eval_macbert_short_ckpt1622/*.json`
- `report_assets/reader_training/*.json`
- 项目源码：`src/`、`scripts/`、`train_reader.py`、`evaluate_reader.py`、`app.py`

## 3. 插入或生成的图

- `report_assets/final_report/fig01_system_architecture.png`
- `report_assets/final_report/fig02_online_qa_flow.png`
- `report_assets/final_report/fig03_reader_training_flow.png`
- `report_assets/final_report/fig04_reader_metric_comparison.png`
- `report_assets/final_report/fig05_error_type_bar.png`
- `report_assets/final_report/fig06_dataset_split_stats.png`
- `report_assets/final_report/fig07_source_distribution.png`
- `report_assets/final_report/fig08_question_type_metrics.png`
- `report_assets/final_report/fig09_answer_length_metrics.png`
- `report_assets/final_report/ui_screenshots/ui_01_home.png`
- `report_assets/final_report/ui_screenshots/ui_02_answer_sijunzi.png`
- `report_assets/final_report/ui_screenshots/ui_03_evidence_reader.png`
- `report_assets/final_report/ui_screenshots/ui_04_history.png`
- `report_assets/final_report/ui_screenshots/ui_05_knowledge.png`
- `report_assets/final_report/ui_screenshots/ui_06_stats.png`

## 4. 截图与人工确认

- 本次已自动截取并插入 Streamlit 真实运行截图：首页、问答结果、证据/Reader 区、历史记录、知识库、数据统计。
- 如果后续 UI 又发生变化，可重新运行 Streamlit 并替换 `report_assets/final_report/ui_screenshots/` 下对应图片，再执行报告生成脚本。
- 学校提供的 `2025-2026-2-实训报告格式.doc` 是旧版二进制 `.doc`，当前环境没有 Word/LibreOffice，无法自动转换为 `.docx` 模板；本报告已按常见高校实验报告格式重建 A4、宋体/黑体、正式封面、页眉页脚和图表样式。

## 5. 指标来源

- Reader v1 指标来自 `report_assets/reader_eval/reader_eval_results.json`。
- Reader v2 指标来自 `report_assets/reader_eval_short_v2/reader_eval_results.json`。
- Reader v3 指标来自 `report_assets/reader_eval_macbert_short/reader_eval_results.json`。
- MacBERT checkpoint-1622 指标来自 `report_assets/reader_eval_macbert_short_ckpt1622/reader_eval_results.json`。
- 错误类型、问题类型、答案长度分层来自 `report_assets/reader_eval/` 下对应 JSON。
- 数据规模来自 `data/reader*_stats.json`、`data/processed/chunks.json` 和 `vector_store/faiss_index/index_config.json`。
- 测试结果来自本次 `python -m pytest -q`，输出为 `44 passed, 2 warnings`。

## 6. 需要人工确认的地方

- 指导教师姓名目前留空。
- Word 报告由 `python-docx` 生成，当前环境未检测到 LibreOffice/soffice，无法执行 DOCX 到 PNG 的自动视觉渲染校验。
- DeepSeek API Key 不应写入报告或提交版本，正式提交建议只用环境变量配置。
- 如需 25-40 页的最终排版效果，建议打开 DOCX 后补充真实系统截图，并检查学校格式要求中的页眉、页脚和封面模板。

## 7. 如何继续修改

- Markdown 源文件：`reports/创新实践高级实训_中医文献问答系统_实验报告.md`。
- Word 文件：`reports/智能2304-202321156089-夏立蕙-创新实践高级实训_中医文献问答系统_实验报告.docx`。
- 图表生成脚本：`scripts/generate_final_report.py`。
- 修改文本或图表后，可重新运行：

```cmd
F:\applications\miniconda3\envs\LLM\python.exe scripts\generate_final_report.py
```
