\#  China Writing Toolkit



本项目是"作品中的中国书写"数字人文研究的技术实现部分，提供自动化标注管理、语义误读分析和交互式可视化等工具。



\## 功能

\- \*\*标注管理\*\*：进度统计、格式校验、任务分配

\- \*\*误读分析\*\*：基于Sentence-BERT的语义相似度计算

\- \*\*可视化画廊\*\*：交互式HTML页面（开发中）

\- \*\*数据库与API\*\*：SQLite + Flask（规划中）



\## 快速开始

1\. 安装依赖：`pip install -r requirements.txt`

2\. 查看标注进度：`python preprocess/preprocess.py stats annotation.xlsx`

3\. 计算误读相似度：`python misreading/misreading.py annotation.xlsx`



\## 技术栈

Python, pandas, Sentence-BERT, SQLite, Flask, ECharts, GitHub Pages

