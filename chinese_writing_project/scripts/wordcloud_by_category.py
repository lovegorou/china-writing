import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题
import pandas as pd
from wordcloud import WordCloud, STOPWORDS
import matplotlib.pyplot as plt
import re
import os

# 读取合并数据
df = pd.read_csv('../output/all_data_merged.csv')

# 提取正样本
df_pos = df[df['label'] == 1]

# 使用内置停用词
custom_stopwords = set(STOPWORDS)
# 添加额外的古英语词和虚词
custom_stopwords.update([
    'thou', 'thy', 'thee', 'thine', 'ye', 'thyself', 'hath', 'dost',
    'did', 'does', 'do', 'done', 'shall', 'will', 'would', 'could',
    'should', 'may', 'might', 'must', 'than', 'then', 'there', 'their',
    'them', 'they', 'this', 'these', 'those', 'which', 'who', 'whom',
    'whose', 'when', 'where', 'whereas', 'whereby', 'wherein', 'whereof'
])


def clean_text(text):
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.lower()
    return text


def generate_wordcloud(texts, title, output_path):
    if len(texts) < 10:
        print(f"  ⚠️ {title} 样本太少（{len(texts)}条），跳过词云")
        return

    combined = ' '.join(texts.tolist())
    cleaned = clean_text(combined)

    wc = WordCloud(
        width=1000,
        height=500,
        background_color='white',
        stopwords=custom_stopwords,
        max_words=80,
        colormap='viridis',
        random_state=42
    ).generate(cleaned)

    plt.figure(figsize=(12, 6))
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    plt.title(title, fontsize=16)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"  ✅ {title} 词云已保存至 {output_path}")


os.makedirs('../output/figures', exist_ok=True)

generate_wordcloud(
    df_pos['text'].fillna(''),
    '全体 中国书写 词云',
    '../output/figures/wordcloud_all_fixed.png'
)

for work in df_pos['work_title'].dropna().unique():
    # 确保 work 是字符串
    work = str(work)
    texts = df_pos[df_pos['work_title'] == work]['text'].fillna('')
    filename = f'../output/figures/wordcloud_{work.replace(" ", "_").replace("/", "_")}_fixed.png'
    generate_wordcloud(texts, f'{work} 中国书写词云', filename)