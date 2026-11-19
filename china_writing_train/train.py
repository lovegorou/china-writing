import os
import pandas as pd
import paddle
from paddle.io import Dataset, DataLoader
from paddlenlp.transformers import BertTokenizer, BertForSequenceClassification
from paddle.optimizer import AdamW
from sklearn.metrics import classification_report, f1_score
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# ==================== 配置 ====================
DATA_PATH = "data/labeled_data.csv"      # 合并后的数据
SAVE_DIR = "saved_model"                 # 模型保存目录
MAX_SEQ_LEN = 256
BATCH_SIZE = 16
EPOCHS = 8
LEARNING_RATE = 2e-5
PATIENCE = 2                             # 早停耐心值
USE_CLASS_WEIGHTS = True                 # 是否使用类别权重

# 模型选择： bert-base-chinese
MODEL_NAME = "bert-base-chinese"

# ==================== 数据读取 ====================
df = pd.read_csv(DATA_PATH)
print(f"总样本数: {len(df)}")
print(df['label'].value_counts())

# 获取所有书名，用于按书划分验证集
books = df['book'].unique()
print(f"书籍分布：{df['book'].value_counts().to_dict()}")

# 留一书交叉验证：用其中一本书作为验证集，其余作为训练集
# 这里我们选择验证集为样本量较少且可能具有代表性的书（比如华夏集 15条），也可以循环评估。
# 为了最终训练，我们采用“留一书”策略：每次选一本书做验证，其余做训练，最终选择平均F1最高的epoch对应的模型。
# 为简化，这里我们固定用 “华夏集” 作为验证集（因为它全部是正样本，能测试模型对正类的泛化），其余作为训练。
# 你也可以改为其他书，或者写循环留一书评估。

val_book = "莎乐美"
train_df = df[df['book'] != val_book]
val_df = df[df['book'] == val_book]

print(f"训练集大小: {len(train_df)}, 验证集大小: {len(val_df)}")
print(f"训练集标签分布: {train_df['label'].value_counts().to_dict()}")
print(f"验证集标签分布: {val_df['label'].value_counts().to_dict()}")

train_texts = train_df['text'].tolist()
train_labels = train_df['label'].tolist()
val_texts = val_df['text'].tolist()
val_labels = val_df['label'].tolist()

# ==================== 自定义 Dataset ====================
class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=256):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        encoded = self.tokenizer(
            text=text,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_attention_mask=True
        )
        return {
            'input_ids': paddle.to_tensor(encoded['input_ids'], dtype='int64'),
            'token_type_ids': paddle.to_tensor(encoded['token_type_ids'], dtype='int64'),
            'attention_mask': paddle.to_tensor(encoded['attention_mask'], dtype='int64'),
            'labels': paddle.to_tensor([label], dtype='int64')
        }

# ==================== 加载模型和分词器 ====================
tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
model = BertForSequenceClassification.from_pretrained(MODEL_NAME, num_classes=2)

# 创建 DataLoader
train_dataset = TextDataset(train_texts, train_labels, tokenizer, MAX_SEQ_LEN)
val_dataset = TextDataset(val_texts, val_labels, tokenizer, MAX_SEQ_LEN)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

# ==================== 损失函数（可选类别权重） ====================
if USE_CLASS_WEIGHTS:
    # 根据训练集类别比例计算权重：负样本多，则正样本权重高
    pos_count = sum(train_labels)
    neg_count = len(train_labels) - pos_count
    weight_pos = neg_count / (pos_count + 1e-9)
    weight_neg = pos_count / (neg_count + 1e-9)
    weights = paddle.to_tensor([weight_neg, weight_pos], dtype='float32')
    criterion = paddle.nn.CrossEntropyLoss(weight=weights)
    print(f"使用类别权重：负样本 {weight_neg:.2f}, 正样本 {weight_pos:.2f}")
else:
    criterion = paddle.nn.CrossEntropyLoss()

# ==================== 优化器 ====================
optimizer = AdamW(learning_rate=LEARNING_RATE, parameters=model.parameters())

# ==================== 训练与早停 ====================
best_f1 = 0.0
best_epoch = 0
no_improve = 0

for epoch in range(1, EPOCHS+1):
    # 训练
    model.train()
    total_loss = 0
    for batch in train_loader:
        logits = model(
            input_ids=batch['input_ids'],
            token_type_ids=batch['token_type_ids'],
            attention_mask=batch['attention_mask']
        )
        loss = criterion(logits, batch['labels'].squeeze(axis=1))
        loss.backward()
        optimizer.step()
        optimizer.clear_grad()
        total_loss += loss.item()
    avg_loss = total_loss / len(train_loader)

    # 验证
    model.eval()
    val_preds = []
    val_true = []
    with paddle.no_grad():
        for batch in val_loader:
            logits = model(
                input_ids=batch['input_ids'],
                token_type_ids=batch['token_type_ids'],
                attention_mask=batch['attention_mask']
            )
            preds = paddle.argmax(logits, axis=1).numpy().tolist()
            labels = batch['labels'].squeeze(axis=1).numpy().tolist()
            val_preds.extend(preds)
            val_true.extend(labels)
    # 计算 F1（正类）
    f1 = f1_score(val_true, val_preds, pos_label=1, zero_division=0)
    print(f"Epoch {epoch}/{EPOCHS} - Loss: {avg_loss:.4f}, Val F1: {f1:.4f}")

    # 早停判断
    if f1 > best_f1:
        best_f1 = f1
        best_epoch = epoch
        no_improve = 0
        # 保存最佳模型
        os.makedirs(SAVE_DIR, exist_ok=True)
        model.save_pretrained(SAVE_DIR)
        tokenizer.save_pretrained(SAVE_DIR)
        print(f"  ✅ 保存最佳模型 (F1={f1:.4f})")
    else:
        no_improve += 1
        if no_improve >= PATIENCE:
            print(f"早停触发，停止训练。最佳 F1 出现在 epoch {best_epoch}")
            break

print(f"\n训练完成！最佳验证 F1: {best_f1:.4f} (epoch {best_epoch})")

# ==================== 加载最佳模型并输出验证集详细报告 ====================
model = BertForSequenceClassification.from_pretrained(SAVE_DIR)
model.eval()
val_preds = []
val_true = []
with paddle.no_grad():
    for batch in val_loader:
        logits = model(
            input_ids=batch['input_ids'],
            token_type_ids=batch['token_type_ids'],
            attention_mask=batch['attention_mask']
        )
        preds = paddle.argmax(logits, axis=1).numpy().tolist()
        labels = batch['labels'].squeeze(axis=1).numpy().tolist()
        val_preds.extend(preds)
        val_true.extend(labels)

print("\n验证集分类报告:")
print(classification_report(val_true, val_preds, labels=[0, 1], target_names=['非中国书写', '中国书写'], zero_division=0))