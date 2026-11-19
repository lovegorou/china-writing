import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

df = pd.read_csv('../output/all_data_merged.csv')

# 只看有 imagination_type 的正样本
df_imag = df[df['imagination_type'].notna()]
print(f"\n有 imagination_type 标注的数据: {len(df_imag)} 条")

# 1. 各作品想象类型分布
imag_cross = pd.crosstab(df_imag['work_title'], df_imag['imagination_type'])
print("\n=== 各作品中国想象类型分布 ===")
print(imag_cross)

# 2. 堆叠柱状图
ax = imag_cross.plot(kind='bar', stacked=True, figsize=(12,6), colormap='Set3')
plt.title('各作品中国想象类型分布')
plt.xlabel('作品')
plt.ylabel('段落数')
plt.legend(title='想象类型', bbox_to_anchor=(1.05, 1))
plt.tight_layout()
plt.savefig('../output/figures/imagination_type_by_work.png', dpi=300)
plt.show()