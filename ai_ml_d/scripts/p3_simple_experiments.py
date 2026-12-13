import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
RESULT_DIR = ROOT / "results"
MODEL_DIR = ROOT / "checkpoints"
RESULT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001


def center_by_pelvis(X):
    N, T, _ = X.shape
    pts = X.reshape(N, T, 33, 3).copy()
    pelvis = (pts[:, :, 23:24, :] + pts[:, :, 24:25, :]) / 2.0
    pts_centered = pts - pelvis
    return pts_centered.reshape(N, T, 99).astype(np.float32)


class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=4):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


class ImprovedMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=4):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.network(x)

def train_and_eval(exp_name, model, X_tr, y_tr, X_va, y_va, device):
    train_dataset = TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.long))
    val_dataset = TensorDataset(torch.tensor(X_va, dtype=torch.float32), torch.tensor(y_va, dtype=torch.long))

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_acc = -1.0
    best_preds = None
    best_state = None

    for epoch in range(EPOCHS):
        model.train()
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(X)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

        model.eval()
        all_preds = []
        with torch.no_grad():
            for X, _ in val_loader:
                X = X.to(device)
                logits = model(X)
                all_preds.append(logits.argmax(dim=1).cpu().numpy())

        preds = np.concatenate(all_preds)
        val_acc = (preds == y_va).mean()

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_preds = preds
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}

    print(f"[{exp_name}] Best Val Accuracy: {best_val_acc * 100:.2f}%")
    return best_preds, best_val_acc, best_state

def main():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(DATA_DIR / "labels.json", "r", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = [k for k, _ in sorted(labels.items(), key=lambda x: x[1])]
    num_classes = len(class_names)

    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")

    print(f"Classes ({num_classes}): {class_names}")
    print(f"Train shape: {X_train.shape}, Val shape: {X_val.shape}\n")

    
    m0 = ActionMLP(num_classes=num_classes).to(device)
    train_and_eval("Exp 0: Baseline MLP (Raw)", m0, X_train, y_train, X_val, y_val, device)

   
    X_train_centered = center_by_pelvis(X_train)
    X_val_centered = center_by_pelvis(X_val)

   
    m1 = ActionMLP(num_classes=num_classes).to(device)
    train_and_eval("Exp 1: Baseline MLP + Pelvis Centering", m1, X_train_centered, y_train, X_val_centered, y_val, device)


    m2 = ImprovedMLP(num_classes=num_classes).to(device)
    preds, best_acc, best_state = train_and_eval(
        "Exp 2: Improved MLP (Dropout 0.3) + Pelvis Centering", m2, X_train_centered, y_train, X_val_centered, y_val, device
    )

  
    torch.save(best_state, MODEL_DIR / "best_final_model.pth")


    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_val, preds):
        cm[t, p] += 1

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels(class_names, rotation=30)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    for i in range(num_classes):
        for j in range(num_classes):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.title(f"Confusion Matrix (Acc: {best_acc * 100:.1f}%)")
    plt.tight_layout()
    plt.savefig(RESULT_DIR / "confusion_matrix.png", dpi=150)

    print(f"\n혼동 행렬 이미지 저장 완료: {RESULT_DIR / 'confusion_matrix.png'}")
    print("\n=== 혼동 행렬 (행: 실제, 열: 예측) ===")
    print("클래스 순서:", class_names)
    print(cm)
    print("\n=== 클래스별 정확도 ===")
    for i, name in enumerate(class_names):
        total = cm[i].sum()
        correct = cm[i, i]
        acc = (correct / total * 100) if total > 0 else 0
        print(f"  {name:12s}: {correct}/{total} ({acc:.1f}%)")

if __name__ == "__main__":
    main()
