import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

df = pd.read_csv('../output/all_data_merged.csv')

# 只看有 element_type 的正样本
df_elem = df[df['element_type'].notna()]
print(f"\n有 element_type 标注的数据: {len(df_elem)} 条")

# 1. 各作品元素类型分布
elem_cross = pd.crosstab(df_elem['work_title'], df_elem['element_type'])
print("\n=== 各作品中国元素类型分布 ===")
print(elem_cross)

# 2. 堆叠柱状图
ax = elem_cross.plot(kind='bar', stacked=True, figsize=(12,6), colormap='Set2')
plt.title('各作品中国元素类型分布')
plt.xlabel('作品')
plt.ylabel('段落数')
plt.legend(title='元素类型', bbox_to_anchor=(1.05, 1))
plt.tight_layout()
plt.savefig('../output/figures/element_type_by_work.png', dpi=300)
plt.show()

# 3. 元素子类型TOP10
subtype_counts = df_elem['element_subtype'].str.split(';', expand=True).stack().value_counts().head(10)
print("\n=== TOP10 中国元素具体类型 ===")
print(subtype_counts)