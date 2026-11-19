# 作品中的中国书写 · China Writing

以四部英文文学作品的段落为语料，标注每段是否包含"中国书写"，并在此基础上做三件事：

1. **标注工具链** —— 段落切分、标注模板生成、进度统计、格式校验、多人任务分配、导出训练集 / TEI 语料；
2. **统计分析** —— 各作品中国书写占比、书写元素与想象类型分布、交叉热力图、词云；
3. **段落级分类** —— 以 `bert-base-chinese` 微调二分类器，自动识别"是否为中国书写"。

配套一个《诗章》误读相似度的探索脚本（Sentence-BERT 语义相似度）。

---

## 数据概览

四部作品共 406 个已标注段落，其中正样本（含中国书写）108 段，占 26.6%。

| 作品 | 作者 | 标注段落 | 正样本 | 占比 |
|---|---|---:|---:|---:|
| 到灯塔去 *To the Lighthouse* | Virginia Woolf | 57 | 27 | 47.4% |
| 莎乐美 *Salomé* | Oscar Wilde | 314 | 63 | 20.1% |
| 老人与海 *The Old Man and the Sea* | Ernest Hemingway | 17 | 0 | 0.0% |
| 华夏集 *Cathay* | Ezra Pound（译） | 15 | 15 | 100% |
| （缺作品名） | — | 3 | 3 | — |
| **合计** | | **406** | **108** | **26.6%** |

标注字段：`work_id`、`work_title`、`author`、`paragraph_id`、`text`、`has_chinese_writing`、`element_type`（书写元素）、`element_subtype`、`imagination_type`（想象类型）、`source_text`、`misreading_score`、`notes`、`label`（0/1，由 `has_chinese_writing` 归一化而来）。

> 语料均为已出版作品的段落级摘录，不含任何个人信息，仅用于学术研究。其中《到灯塔去》《莎乐美》《华夏集》已进入公有领域，《老人与海》在美国仍受版权保护，如需再分发请自行评估。

---

## 目录结构

```
china-writing/
├── preprocess/preprocess.py        # 标注工具链 CLI（唯一正式副本）
├── misreading/misreading.py        # 《诗章》英中文本语义相似度
│
├── chinese_writing_project/        # 标注数据 + 统计分析
│   ├── data/                       # 4 份标注模板 xlsx（正式副本）
│   ├── scripts/                    # 合并与可视化脚本
│   └── output/
│       ├── all_data_merged.csv/xlsx
│       └── figures/                # 8 张结果图
│
├── china_writing_train/            # 段落级分类模型
│   ├── data/                       # train_1~4.csv、labeled_data.csv
│   ├── merge_data.py               # 4 份 CSV → labeled_data.csv
│   ├── train.py                    # BERT 微调 + 早停 + F1 报告
│   ├── predict.py                  # 批量预测新文本
│   └── saved_model/                # config/vocab（权重不入库，见下）
│
├── corpus_1~4.xml                  # 四部作品的 TEI P5 语料
├── paras.csv                       # 段落切分结果（paragraph_id, text）
├── requirements.txt
├── database/ docs/ web/            # 预留目录，暂无内容
└── README.md
```

根目录下的 `annotation_template_*.xlsx`、`train_*.csv`、`preprocess.py` 是本地运行时的副本，数据以各子项目 `data/` 目录为准，已被 `.gitignore` 排除，避免同一份数据在仓库里存两遍。

---

## 环境

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
```

PaddlePaddle 尚未提供 Python 3.13 的 wheel，训练部分请使用 **Python 3.8–3.12**。

---

## 使用流程

### 1. 标注工具链

```bash
# 全文 → 段落级 CSV
python preprocess/preprocess.py txt2csv 到灯塔去.txt --output paras.csv --min-len 50

# 生成空白标注模板
python preprocess/preprocess.py template --work-id WOOLF_01 \
    --work-title "To the Lighthouse" --author "Virginia Woolf" \
    --output "annotation_template_1(到灯塔去).xlsx"

# 查看标注进度 / 校验格式 / 把任务分给多人
python preprocess/preprocess.py stats    "chinese_writing_project/data/annotation_template_1(到灯塔去).xlsx"
python preprocess/preprocess.py validate "chinese_writing_project/data/annotation_template_1(到灯塔去).xlsx"
python preprocess/preprocess.py split    "chinese_writing_project/data/annotation_template_1(到灯塔去).xlsx" --workers 3

# 导出训练集与 TEI 语料
python preprocess/preprocess.py train "annotation_template_1(到灯塔去).xlsx" --output train_1.csv
python preprocess/preprocess.py tei   "annotation_template_1(到灯塔去).xlsx" --output corpus_1.xml
```

### 2. 统计分析

脚本之间通过 `../output/all_data_merged.csv` 传递数据，**需在 `scripts/` 目录下运行**：

```bash
cd chinese_writing_project/scripts
python merge_data.py             # 4 份 xlsx → output/all_data_merged.csv/.xlsx
python exploratory_analysis.py   # 占比柱状图、高频词、关键词热力图
python by_element_type.py        # 书写元素类型 × 作品
python by_imagination_type.py    # 想象类型 × 作品
python cross_analysis.py         # 元素 × 想象类型交叉热力图
python wordcloud_by_category.py  # 总体与分作品词云
```

### 3. 段落级分类

```bash
cd china_writing_train
python merge_data.py   # train_1~4.csv → data/labeled_data.csv
python train.py        # 微调 bert-base-chinese，输出 F1 与分类报告
python predict.py      # 批量预测 data/shi_zhang_chapters.txt
```

训练配置见 `train.py` 顶部：`MAX_SEQ_LEN=256`、`BATCH_SIZE=16`、`EPOCHS=8`、`LEARNING_RATE=2e-5`、`PATIENCE=2`，按训练集类别比例加权交叉熵；采用**留一书验证**，当前固定以《莎乐美》为验证集，其余三本为训练集。

`predict.py` 依赖的 `data/shi_zhang_chapters.txt`（《诗章》原文）未随仓库提供，需自行放入后再运行。

### 4. 误读分析

```bash
python misreading/misreading.py "chinese_writing_project/data/annotation_template_1(到灯塔去).xlsx"
```

---

## 结果图

| 各作品中国书写占比 | 书写元素 × 作品 |
|---|---|
| ![占比](chinese_writing_project/output/figures/positive_ratio_by_work.png) | ![元素类型](chinese_writing_project/output/figures/element_type_by_work.png) |

| 想象类型 × 作品 | 元素 × 想象类型交叉热力图 |
|---|---|
| ![想象类型](chinese_writing_project/output/figures/imagination_type_by_work.png) | ![交叉热力图](chinese_writing_project/output/figures/element_imagination_cross_heatmap.png) |

![总体词云](chinese_writing_project/output/figures/wordcloud_all_fixed.png)

---

## 关于模型权重

`saved_model/model_state.pdparams` 约 390 MB，超过 GitHub 单文件 100 MB 的限制，因此**未纳入版本控制**。仓库只保留 `config.json`、`vocab.txt`、tokenizer 配置等小文件；重新运行 `train.py` 即可生成权重。

---

## 已知问题 / 待办

- `all_data_merged.csv`（406 行）与 `labeled_data.csv`（404 行）存在小幅不一致，且前者有 3 行 `work_title` 为空 —— 建议以 `data/` 下的 xlsx 为唯一数据源重新导出；
- 《老人与海》已标注的 17 段全部为负样本，《莎乐美》正样本占比 20%，验证集与训练集分布差异较大，F1 波动需结合具体阈值解读；
- `train.py` 中"固定用华夏集作验证集"的注释与实际使用的 `val_book = "莎乐美"` 不符，注释需修正；
- `database/`（SQLite + Flask API）与 `web/`（交互式可视化）为规划中模块，尚未实现。
