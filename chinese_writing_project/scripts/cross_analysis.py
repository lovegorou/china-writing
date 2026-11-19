import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示问题
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

df = pd.read_csv('../output/all_data_merged.csv')

# 取同时有 element_type 和 imagination_type 的数据
df_cross = df[df['element_type'].notna() & df['imagination_type'].notna()]
print(f"\n有完整双标签的数据: {len(df_cross)} 条")

# 交叉表
cross_tab = pd.crosstab(df_cross['element_type'], df_cross['imagination_type'])
print("\n=== 元素类型 × 想象类型 交叉表 ===")
print(cross_tab)

# 热力图
plt.figure(figsize=(10,6))
sns.heatmap(cross_tab, annot=True, cmap='Blues', fmt='.0f')
plt.title('元素类型 × 想象类型 交叉热力图')
plt.tight_layout()
plt.savefig('../output/figures/element_imagination_cross_heatmap.png', dpi=300)
plt.show()