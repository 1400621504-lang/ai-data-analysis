# AI 数据智能分析系统

自然语言驱动的自动化数据分析工具。加载数据自动完成清洗分析，支持用日常语言查询数据。

## 技术栈

- pandas + matplotlib — 数据处理与可视化
- DeepSeek API — 自然语言查询
- 自动数据清洗 — 缺失值检测与填充

## 快速启动

```bash
pip install pandas matplotlib openai python-dotenv
python app.py
# 输入问题如: "哪个产品卖得最好？"
```

## 功能

- 自动数据清洗（缺失值填充、统计聚合）
- 多维度分组统计 + 可视化图表
- 自然语言口语化查询数据
