"""
误读分析原型：使用 Sentence-BERT 计算英文段落与中文原典的语义相似度
需要安装: pip install sentence-transformers pandas openpyxl
"""

import pandas as pd
from sentence_transformers import SentenceTransformer, util
import sys

def load_model():
    """加载多语言模型，首次运行会下载~200MB"""
    print("🔽 正在加载模型...")
    model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
    print("✅ 模型加载完成")
    return model

def compute_similarity(model, english_text, chinese_text):
    """计算两段文本的余弦相似度，返回0~1之间的值"""
    emb_eng = model.encode(english_text, convert_to_tensor=True)
    emb_chi = model.encode(chinese_text, convert_to_tensor=True)
    score = util.cos_sim(emb_eng, emb_chi).item()
    return score

def main():
    # 检查命令行参数
    if len(sys.argv) < 2:
        print("用法: python misreading.py <标注好的Excel文件路径>")
        print("示例: python misreading.py annotation_template.xlsx")
        return

    excel_path = sys.argv[1]
    try:
        df = pd.read_excel(excel_path)
    except Exception as e:
        print(f"❌ 无法读取文件: {e}")
        return

    # 筛选 source_text 非空的行
    df_valid = df[df['source_text'].notna() & (df['source_text'].astype(str).str.strip() != '')].copy()
    if len(df_valid) == 0:
        print("⚠️ 没有找到任何 source_text 非空的行，无法进行误读分析。")
        return

    print(f"📊 共找到 {len(df_valid)} 条有中文原典的段落")

    model = load_model()
    results = []

    for idx, row in df_valid.iterrows():
        eng = str(row['text'])
        chi = str(row['source_text'])
        sim = compute_similarity(model, eng, chi)
        results.append({
            'work_id': row.get('work_id', ''),
            'paragraph_id': row.get('paragraph_id', ''),
            'english_text': eng[:100] + '...' if len(eng) > 100 else eng,
            'chinese_source': chi,
            'similarity_score': round(sim, 4)
        })
        print(f"  段落 {row.get('paragraph_id','?')}: 相似度 = {sim:.4f}")

    # 保存结果
    result_df = pd.DataFrame(results)
    output_file = 'misreading_results.csv'
    result_df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"✅ 结果已保存至 {output_file}")

    # 简单统计
    if len(results) > 0:
        scores = [r['similarity_score'] for r in results]
        print(f"\n📈 统计: 平均相似度 = {sum(scores)/len(scores):.4f}, "
              f"最高 = {max(scores):.4f}, 最低 = {min(scores):.4f}")

if __name__ == '__main__':
    main()