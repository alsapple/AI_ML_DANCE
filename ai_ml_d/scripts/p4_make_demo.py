import json
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "data" / "dataset"
MODEL_PATH = ROOT / "checkpoints" / "best_final_model.pth"
RESULT_DIR = ROOT / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)
OUT_VIDEO = RESULT_DIR / "demo_video.mp4"


POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),  
    (11, 23), (12, 24), (23, 24),                      
    (23, 25), (25, 27), (27, 29), (27, 31),          
    (24, 26), (26, 28), (28, 30), (28, 32),            
    (0, 11), (0, 12)                                   
]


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


def center_by_pelvis_batch(X):
    N, T, _ = X.shape
    pts = X.reshape(N, T, 33, 3).copy()
    pelvis = (pts[:, :, 23:24, :] + pts[:, :, 24:25, :]) / 2.0
    pts_centered = pts - pelvis
    return pts_centered.reshape(N, T, 99).astype(np.float32)


def draw_skeleton_frame(pts_33x3, W, H):
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    canvas[:] = (28, 32, 38)

    for gx in range(0, W, 80):
        cv2.line(canvas, (gx, 0), (gx, H), (40, 45, 52), 1)
    for gy in range(0, H, 80):
        cv2.line(canvas, (0, gy), (W, gy), (40, 45, 52), 1)

    xy = pts_33x3[:, :2].copy()
    center = xy.mean(axis=0)
    xy_norm = (xy - center) * 520 + np.array([W / 2, H / 2 + 60])
    coords = xy_norm.astype(int)

    for a, b in POSE_CONNECTIONS:
        if 0 <= coords[a][0] < W and 0 <= coords[a][1] < H and 0 <= coords[b][0] < W and 0 <= coords[b][1] < H:
            cv2.line(canvas, tuple(coords[a]), tuple(coords[b]), (0, 220, 255), 4)

    for idx in range(11, 33):
        cx, cy = coords[idx]
        if 0 <= cx < W and 0 <= cy < H:
            cv2.circle(canvas, (cx, cy), 6, (255, 255, 255), -1)
            cv2.circle(canvas, (cx, cy), 4, (0, 140, 255), -1)

    head_x, head_y = coords[0]
    if 0 <= head_x < W and 0 <= head_y < H:
        cv2.circle(canvas, (head_x, head_y), 18, (0, 220, 255), 3)

    return canvas


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(DATASET_DIR / "labels.json", "r", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = [k for k, _ in sorted(labels.items(), key=lambda x: x[1])]

    X_val = np.load(DATASET_DIR / "X_val.npy")
    y_val = np.load(DATASET_DIR / "y_val.npy")
    X_val_centered = center_by_pelvis_batch(X_val)

    model = ImprovedMLP(num_classes=len(class_names)).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    with torch.no_grad():
        logits = model(torch.tensor(X_val_centered, device=device))
        probs_all = torch.softmax(logits, dim=1).cpu().numpy()
        preds_all = np.argmax(probs_all, axis=1)

    selected_indices = []
    for cls_idx, cls_name in enumerate(class_names):
        cls_indices = np.where(y_val == cls_idx)[0]
        correct_idx = [i for i in cls_indices if preds_all[i] == cls_idx]
        wrong_idx = [i for i in cls_indices if preds_all[i] != cls_idx]

        if correct_idx:
            selected_indices.append(correct_idx[0])
        if wrong_idx and cls_name in ("step_touch", "spin"):
            selected_indices.append(wrong_idx[0])
        elif not correct_idx and len(cls_indices) > 0:
            selected_indices.append(cls_indices[0])

    W, H, FPS = 720, 1080, 15
    writer = cv2.VideoWriter(str(OUT_VIDEO), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))

    for seq_idx in selected_indices:
        true_cls = class_names[y_val[seq_idx]]
        pred_cls = class_names[preds_all[seq_idx]]
        conf = probs_all[seq_idx][preds_all[seq_idx]] * 100
        is_correct = (true_cls == pred_cls)

        box_color = (0, 180, 0) if is_correct else (0, 0, 230)
        status = "CORRECT" if is_correct else "WRONG (Analysis)"
        seq_pts = X_val[seq_idx].reshape(30, 33, 3)

        for _ in range(2):
            for t in range(30):
                frame = draw_skeleton_frame(seq_pts[t], W, H)

                cv2.rectangle(frame, (20, 20), (W - 20, 155), (15, 18, 22), -1)
                cv2.rectangle(frame, (20, 20), (W - 20, 155), box_color, 4)
                cv2.putText(frame, f"Unseen Val Sample #{seq_idx} | True: {true_cls}", (35, 65),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
                cv2.putText(frame, f"Pred: {pred_cls} ({conf:.1f}%) [{status}]", (35, 118),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (100, 255, 100) if is_correct else (100, 140, 255), 2)
                cv2.putText(frame, f"Frame: {t + 1}/30", (35, H - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 2)

                writer.write(frame)
                cv2.imshow("Demo Preview (Press Q to skip)", frame)
                if cv2.waitKey(int(1000 / FPS)) & 0xFF == ord("q"):
                    break

    writer.release()
    cv2.destroyAllWindows()
    print(f"\n데모 영상 생성 완료: {OUT_VIDEO}")


if __name__ == "__main__":
    main()