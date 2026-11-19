import os
import re
import pandas as pd
import paddle
from paddlenlp.transformers import BertTokenizer, BertForSequenceClassification

# ==================== 配置 ====================
MODEL_PATH = "saved_model"                       # 训练好的模型路径
BOOK_PATH = "data/shi_zhang_chapters.txt"        # 待预测文本
THRESHOLD = 0.7                                  # 阈值，可根据验证集调整
MAX_SEQ_LEN = 256
BATCH_SIZE = 16
MIN_LEN = 30                                     # 段落最小长度
OUTPUT_CSV = "prediction_results.csv"

# ==================== 加载模型 ====================
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"模型路径不存在：{MODEL_PATH}，请先运行 train.py 训练模型")
if not os.path.exists(BOOK_PATH):
    raise FileNotFoundError(f"书籍文件不存在：{BOOK_PATH}，请将《诗章》文本放入 data/ 文件夹")

tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
model = BertForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

# ==================== 切分段落 ====================
def split_paragraphs(path):
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()
    # 按一个或多个空行切分
    paras = [p.strip() for p in re.split(r'\n\s*\n', text) if len(p.strip()) >= MIN_LEN]
    return paras

paras = split_paragraphs(BOOK_PATH)
print(f"共切分出 {len(paras)} 个有效段落")

# ==================== 批量推理 ====================
results = []
with paddle.no_grad():
    for i in range(0, len(paras), BATCH_SIZE):
        batch = paras[i:i+BATCH_SIZE]
        encoded = tokenizer(
            batch,
            max_length=MAX_SEQ_LEN,
            padding='max_length',
            truncation=True,
            return_attention_mask=True
        )
        logits = model(
            input_ids=paddle.to_tensor(encoded['input_ids'], dtype='int64'),
            token_type_ids=paddle.to_tensor(encoded['token_type_ids'], dtype='int64'),
            attention_mask=paddle.to_tensor(encoded['attention_mask'], dtype='int64')
        )
        probs = paddle.nn.functional.softmax(logits, axis=1)[:, 1]   # 正类概率

        for j, prob in enumerate(probs.numpy().tolist()):
            txt = batch[j]
            results.append({
                'paragraph_id': i + j + 1,
                'text': txt[:200] + '...' if len(txt) > 200 else txt,
                'probability': round(prob, 4),
                'prediction': '中国书写' if prob >= THRESHOLD else '非中国书写'
            })

# ==================== 保存结果 ====================
df = pd.DataFrame(results)
df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')
print(f"结果已保存至 {OUTPUT_CSV}")
print(f"总计 {len(df)} 段，预测为「中国书写」: {df[df.prediction=='中国书写'].shape[0]} 段")

# 高置信度候选
high_conf = df[df.probability >= 0.85]
print(f"高置信度候选(≥0.85): {high_conf.shape[0]} 段")
high_conf.to_csv("high_confidence_candidates.csv", index=False, encoding='utf-8-sig')