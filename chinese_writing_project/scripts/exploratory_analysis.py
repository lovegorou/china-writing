import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体显示中文
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer
import numpy as np
import os

# 读取合并数据
df = pd.read_csv('../output/all_data_merged.csv')

# ========== 1. 各作品正样本占比 ==========
work_stats = df.groupby('work_title').agg(
    总段数=('label', 'count'),
    正样本=('label', 'sum')
).reset_index()
work_stats['占比'] = (work_stats['正样本'] / work_stats['总段数'] * 100).round(1)

print("\n=== 各作品中国书写占比 ===")
print(work_stats)

# 画柱状图
plt.figure(figsize=(10,6))
bars = plt.bar(work_stats['work_title'], work_stats['占比'], color='coral')
plt.ylabel('中国书写占比 (%)')
plt.title('各作品中国书写占比')
plt.ylim(0, 100)
# 在柱子上标数字
for bar, val in zip(bars, work_stats['占比']):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'{val}%', ha='center')
plt.tight_layout()
os.makedirs('../output/figures', exist_ok=True)
plt.savefig('../output/figures/positive_ratio_by_work.png', dpi=300)
plt.show()

# ========== 2. 正样本高频词 ==========
df_pos = df[df['label'] == 1]
vectorizer = CountVectorizer(stop_words='english', max_features=30, min_df=2)
X = vectorizer.fit_transform(df_pos['text'].fillna(''))
words = vectorizer.get_feature_names_out()
freq = np.array(X.sum(axis=0)).flatten()
freq_df = pd.DataFrame({'word': words, 'freq': freq}).sort_values('freq', ascending=False)

print("\n=== 中国书写段落高频词 TOP20 ===")
print(freq_df.head(20))

# ========== 3. 热力图：各作品中国关键词对比 ==========
keywords = ['china', 'chinese', 'confucius', 'tao', 'porcelain', 'peking', 'silk', 'emperor', 'jade', 'pearl']
# 过滤掉数据中不存在的词，避免KeyError
keywords = [k for k in keywords if k in vectorizer.get_feature_names_out()]

if keywords:
    result = []
    for work in work_stats['work_title']:
        texts = df[df['work_title'] == work]['text'].fillna('')
        vec = CountVectorizer(stop_words='english', vocabulary=keywords)
        Xk = vec.fit_transform(texts)
        result.append(np.array(Xk.sum(axis=0)).flatten())

    heatmap_data = pd.DataFrame(result, columns=keywords, index=work_stats['work_title'])
    plt.figure(figsize=(12,6))
    sns.heatmap(heatmap_data, annot=True, cmap='YlOrRd', fmt='.0f')
    plt.title('各作品中国关键词频次对比')
    plt.tight_layout()
    plt.savefig('../output/figures/keyword_heatmap.png', dpi=300)
    plt.show()
else:
    print("⚠️ 未找到预设的中国关键词，跳过热力图")
