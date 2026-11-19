import pandas as pd
import os

# 读4个Excel文件（注意：要把你的实际文件名改对，括号里的书名可能含特殊字符，复制时要小心）
df1 = pd.read_excel('../data/annotation_template_1(到灯塔去).xlsx')
df2 = pd.read_excel('../data/annotation_template_2(莎乐美).xlsx')
df3 = pd.read_excel('../data/annotation_template_3(老人与海).xlsx')
df4 = pd.read_excel('../data/annotation_template_4(华夏集).xlsx')

# 统一列名，避免个别Excel用“是/否”格式不统一
for df in [df1, df2, df3, df4]:
    # 如果有 has_chinese_writing 列，统一转换成 label 0/1
    if 'has_chinese_writing' in df.columns:
        df['label'] = df['has_chinese_writing'].apply(lambda x: 1 if x in ['是', 'Yes', 'yes', '1'] else 0)

# 合并
df_all = pd.concat([df1, df2, df3, df4], ignore_index=True)

# 查看统计
print("=== 合并统计 ===")
print(f"总段落数: {len(df_all)}")
print(f"正样本(有中国书写): {df_all['label'].sum()}")
print(f"负样本: {len(df_all) - df_all['label'].sum()}")
print("\n各作品分布:")
print(df_all['work_title'].value_counts())

# 保存合并后的数据
os.makedirs('../output', exist_ok=True)
df_all.to_excel('../output/all_data_merged.xlsx', index=False)
df_all.to_csv('../output/all_data_merged.csv', index=False)

print("\n✅ 合并完成！文件保存在 output/all_data_merged.xlsx")