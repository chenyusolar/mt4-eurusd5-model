import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# =============================
# 基本配置
# =============================
DATASET_PATH = "dataset_indicators.csv"
SEQ_LEN = 60
FEATURE_DIM = 6
NUM_CLASSES = 3
BATCH_SIZE = 128
EPOCHS = 20
LR = 1e-3
ONNX_PATH = "forex_lstm.onnx"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =============================
# Step 1: 加载 & 整理数据
# =============================
print("📥 Loading dataset...")

df = pd.read_csv(DATASET_PATH)

X = df.iloc[:, :-1].values
y = df["label"].values

# label: -1,0,1 -> 0,1,2
y = y + 1

X = X.reshape(len(X), SEQ_LEN, FEATURE_DIM)

split = int(len(X) * 0.8)
X_train, X_val = X[:split], X[split:]
y_train, y_val = y[:split], y[split:]

X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
X_val = torch.tensor(X_val, dtype=torch.float32)
y_val = torch.tensor(y_val, dtype=torch.long)

train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=BATCH_SIZE,
    shuffle=False
)

val_loader = DataLoader(
    TensorDataset(X_val, y_val),
    batch_size=BATCH_SIZE,
    shuffle=False
)

print(f"✅ Train samples: {len(X_train)}")
print(f"✅ Val samples:   {len(X_val)}")


# =============================
# Step 2: 定义模型
# =============================
class ForexLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm1 = nn.LSTM(FEATURE_DIM, 64, batch_first=True)
        self.lstm2 = nn.LSTM(64, 32, batch_first=True)
        self.fc = nn.Linear(32, NUM_CLASSES)

    def forward(self, x):
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(x)
        x = x[:, -1, :]
        return self.fc(x)


model = ForexLSTM().to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)


# =============================
# Step 3: 训练 & 验证
# =============================
def evaluate():
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            pred = model(xb).argmax(dim=1)
            correct += (pred == yb).sum().item()
            total += len(yb)
    return correct / total


print("🚀 Start training...")
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0.0

    for xb, yb in train_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)

        optimizer.zero_grad()
        out = model(xb)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    val_acc = evaluate()
    print(
        f"Epoch {epoch+1:02d} | "
        f"Loss: {total_loss:.4f} | "
        f"Val Acc: {val_acc:.4f}"
    )


# =============================
# Step 4: 导出 ONNX
# =============================
print("📦 Exporting ONNX model...")

dummy_input = torch.randn(1, SEQ_LEN, FEATURE_DIM).to(DEVICE)

torch.onnx.export(
    model,
    dummy_input,
    ONNX_PATH,
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={
        "input": {0: "batch"},
        "output": {0: "batch"}
    },
    opset_version=13
)

print(f"✅ ONNX model saved to: {ONNX_PATH}")
print("🎉 trainmodel.py 完成")
