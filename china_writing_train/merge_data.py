import pandas as pd
import os

# 原始文件路径
data_dir = "data"
files = {
    "train_1.csv": "到灯塔去",
    "train_2.csv": "莎乐美",
    "train_3.csv": "老人与海",
    "train_4.csv": "华夏集"
}

# 合并
df_list = []
for fname, book in files.items():
    path = os.path.join(data_dir, fname)
    if not os.path.exists(path):
        print(f"警告：找不到 {path}，跳过")
        continue
    df = pd.read_csv(path)
    # 确保列名是 text, label
    if not {'text', 'label'}.issubset(df.columns):
        raise ValueError(f"{fname} 缺少 'text' 或 'label' 列，实际列：{df.columns.tolist()}")
    df['book'] = book   # 添加来源书列，用于后续分析
    df_list.append(df)

merged = pd.concat(df_list, ignore_index=True)

# 去除完全重复的文本
merged = merged.drop_duplicates(subset=['text'])

# 过滤空文本（长度小于10的丢弃）
merged = merged[merged['text'].str.len() >= 10]

# 检查标签值
if not merged['label'].isin([0,1]).all():
    print("发现无效标签，已过滤")
    merged = merged[merged['label'].isin([0,1])]

# 保存
output_path = os.path.join(data_dir, "labeled_data.csv")
merged.to_csv(output_path, index=False, encoding='utf-8')
print(f"合并完成，共 {len(merged)} 条，保存至 {output_path}")
print(merged['label'].value_counts())