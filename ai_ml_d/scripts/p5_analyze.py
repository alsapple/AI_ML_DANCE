
import os
from glob import glob

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_KP_DIR = os.path.join(ROOT, "data", "raw_keypoints")
VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
PROC_DIR = os.path.join(ROOT, "data", "processed")
REPORT_DIR = os.path.join(ROOT, "data", "report")
os.makedirs(REPORT_DIR, exist_ok=True)


L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, L_WRIST, R_WRIST = 13, 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, L_ANKLE, R_ANKLE = 25, 27, 28
L_HEEL, R_HEEL = 29, 30
L_FOOT, R_FOOT = 31, 32

BONES = {
    "L upper arm": (L_SHOULDER, L_ELBOW),
    "L forearm": (L_ELBOW, L_WRIST),
    "L thigh": (L_HIP, L_KNEE),
    "L shin": (L_KNEE, L_ANKLE),
}


SG_WINDOW = 11     
SG_POLY = 3


def get_fps(base, default=30.0):
    
    try:
        import cv2
        cap = cv2.VideoCapture(os.path.join(VIDEO_DIR, base + ".mp4"))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if fps and fps > 1:
            return float(fps)
    except Exception:
        pass
    return default


def detection_stats(base):

    path = os.path.join(RAW_KP_DIR, base + ".npz")
    if not os.path.exists(path):
        return None
    data = np.load(path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    frames = np.sort(df["frame"].unique().astype(int))
    span = int(frames.max()) + 1
    lower = df[df["landmark"].isin([L_ANKLE, R_ANKLE, L_HEEL, R_HEEL, L_FOOT, R_FOOT])]
    per_frame_vis = lower.groupby("frame")["visibility"].mean()
    return {
        "detected_frames": len(frames),
        "missing_frames_inside_range": span - len(frames),
        "mean_visibility_all": float(df["visibility"].mean()),
        "mean_visibility_lower_body": float(lower["visibility"].mean()),
        "frames_low_visibility_feet(<0.5)": int((per_frame_vis < 0.5).sum()),
    }


def jitter(seq, fps):
   
    acc = np.diff(seq, n=2, axis=0) * fps ** 2        
    total = np.linalg.norm(acc, axis=2).mean()
    y_only = np.abs(acc[:, :, 1]).mean()
    return float(total), float(y_only)


def bone_len(seq, a, b):
    return np.linalg.norm(seq[:, a] - seq[:, b], axis=1)


def clamp_stats(raw):
    
    foot = np.minimum(raw[:, L_FOOT, 1], raw[:, R_FOOT, 1])
    shifted = raw[:, :, 1] - foot[:, None]
    clamped = shifted < 0
    return float(clamped.mean()), clamped.mean(axis=0)   


def smooth(seq):
    if len(seq) < SG_WINDOW:
        return seq.copy()
    out = savgol_filter(seq, window_length=SG_WINDOW, polyorder=SG_POLY, axis=0)
    out[:, :, 1] = np.maximum(out[:, :, 1], 0)          
    return out


def export_csv(motion, path):
    T, N, _ = motion.shape
    rows = [[t, j, *motion[t, j], 1.0] for t in range(T) for j in range(N)]
    pd.DataFrame(rows, columns=["frame", "landmark", "x", "y", "z", "visibility"]).to_csv(
        path, index=False)



def fig_problems(raw, t, base):
    fig, ax = plt.subplots(2, 2, figsize=(13, 7.5))

    ax[0, 0].plot(t, raw[:, L_FOOT, 1], label="left foot (31)")
    ax[0, 0].plot(t, raw[:, R_FOOT, 1], label="right foot (32)")
    ax[0, 0].set_title("(a) Raw foot height (relative to pelvis)")
    ax[0, 0].set_ylabel("y [m]")
    ax[0, 0].legend()

    ax[0, 1].plot(t, raw[:, L_WRIST, 1], label="left wrist (15)", lw=0.9)
    ax[0, 1].plot(t, raw[:, R_WRIST, 1], label="right wrist (16)", lw=0.9)
    ax[0, 1].set_title("(b) Raw wrist trajectory (y) - jitter")
    ax[0, 1].set_ylabel("y [m]")
    ax[0, 1].legend()

    for name, (a, b) in BONES.items():
        ax[1, 0].plot(t, bone_len(raw, a, b) * 100, label=name, lw=0.9)
    ax[1, 0].set_title("(c) Bone length over time (should be constant)")
    ax[1, 0].set_ylabel("length [cm]")
    ax[1, 0].legend(ncol=2, fontsize=8)

    return fig, ax


def finish_problem_fig(fig, ax, raw, t, fps):
    for j, name in [(L_WRIST, "left wrist"), (R_WRIST, "right wrist")]:
        speed = np.linalg.norm(np.diff(raw[:, j], axis=0), axis=1) * fps
        ax[1, 1].plot(t[1:], speed, label=name, lw=0.9)
    ax[1, 1].set_title("(d) Wrist speed - sudden spikes")
    ax[1, 1].set_ylabel("speed [m/s]")
    ax[1, 1].legend()
    for a in ax.ravel():
        a.set_xlabel("time [s]")
        a.grid(alpha=0.3)
    fig.tight_layout()


def fig_before_after(raw, tgt, sm, t, fps, metrics):
    fig, ax = plt.subplots(2, 2, figsize=(13, 7.5))

    raw_low = np.minimum(raw[:, L_FOOT, 1], raw[:, R_FOOT, 1])
    tgt_low = np.minimum(tgt[:, L_FOOT, 1], tgt[:, R_FOOT, 1])
    ax[0, 0].plot(t, raw_low, label="raw")
    ax[0, 0].plot(t, tgt_low, label="height-corrected")
    ax[0, 0].set_title("(a) Lowest foot height")
    ax[0, 0].set_ylabel("y [m]")
    ax[0, 0].legend()

    raw_hip = (raw[:, L_HIP, 1] + raw[:, R_HIP, 1]) / 2
    tgt_hip = (tgt[:, L_HIP, 1] + tgt[:, R_HIP, 1]) / 2
    ax[0, 1].plot(t, raw_hip, label="raw")
    ax[0, 1].plot(t, tgt_hip, label="height-corrected")
    ax[0, 1].set_title("(b) Pelvis height above ground")
    ax[0, 1].set_ylabel("y [m]")
    ax[0, 1].legend()

    ax[1, 0].plot(t, raw[:, L_ANKLE, 1], label="raw", lw=0.9)
    ax[1, 0].plot(t, tgt[:, L_ANKLE, 1], label="height-corrected", lw=0.9)
    ax[1, 0].set_title("(c) Left ankle y (clamping to 0 flattens low values)")
    ax[1, 0].set_ylabel("y [m]")
    ax[1, 0].legend()

    names = ["raw", "height-corrected", "+ smoothing"]
    vals = [metrics["jitter_raw"], metrics["jitter_target"], metrics["jitter_smooth"]]
    bars = ax[1, 1].bar(names, vals, color=["#9aa5b1", "#3b82f6", "#10b981"])
    ax[1, 1].set_title("(d) Mean acceleration magnitude (jitter)")
    ax[1, 1].set_ylabel("m/s$^2$")
    for b, v in zip(bars, vals):
        ax[1, 1].text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom")

    for a in ax.ravel()[:3]:
        a.set_xlabel("time [s]")
        a.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def fig_smoothing_zoom(tgt, sm, t, fps):
   
    joint = R_WRIST
    win = int(min(len(t), max(30, 3 * fps)))
    speed = np.linalg.norm(np.diff(tgt[:, joint], axis=0), axis=1)
    csum = np.convolve(speed, np.ones(win) / win, mode="valid")
    s = int(np.argmax(csum)) if len(csum) else 0
    e = min(len(t), s + win)

    fig, ax = plt.subplots(1, 1, figsize=(9, 4))
    ax.plot(t[s:e], tgt[s:e, joint, 1], label="before smoothing", lw=1.2)
    ax.plot(t[s:e], sm[s:e, joint, 1], label=f"Savitzky-Golay (w={SG_WINDOW}, p={SG_POLY})", lw=1.8)
    ax.set_title("Right wrist y - before / after smoothing (zoom)")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("y [m]")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig



def analyze(base):
    raw = np.load(os.path.join(PROC_DIR, base + "_raw.npy"))
    tgt = np.load(os.path.join(PROC_DIR, base + "_target.npy"))
    sm = smooth(tgt)
    np.save(os.path.join(PROC_DIR, base + "_smooth.npy"), sm)
    export_csv(sm, os.path.join(PROC_DIR, base + "_smooth.csv"))

    fps = get_fps(base)
    T = len(raw)
    t = np.arange(T) / fps

    m = {"file": base, "frames": T, "fps": fps, "duration_s": T / fps}

  
    det = detection_stats(base)
    if det:
        m.update(det)

  
    raw_low = np.minimum(raw[:, L_FOOT, 1], raw[:, R_FOOT, 1])
    m["raw_lowest_foot_mean_m"] = float(raw_low.mean())
    m["raw_lowest_foot_std_m"] = float(raw_low.std())
    m["raw_lowest_foot_range_m"] = float(raw_low.max() - raw_low.min())


    tgt_low = np.minimum(tgt[:, L_FOOT, 1], tgt[:, R_FOOT, 1])
    m["target_lowest_foot_max_m"] = float(np.abs(tgt_low).max())
    tgt_hip = (tgt[:, L_HIP, 1] + tgt[:, R_HIP, 1]) / 2
    m["target_pelvis_height_mean_m"] = float(tgt_hip.mean())
    m["target_pelvis_height_std_m"] = float(tgt_hip.std())

    ratio, per_joint = clamp_stats(raw)
    m["clamped_ratio_all_joints"] = ratio
    m["clamped_ratio_L_ankle"] = float(per_joint[L_ANKLE])
    m["clamped_ratio_R_ankle"] = float(per_joint[R_ANKLE])
    m["clamped_ratio_L_heel"] = float(per_joint[L_HEEL])
    m["clamped_ratio_R_heel"] = float(per_joint[R_HEEL])

    
    for key, seq in [("raw", raw), ("target", tgt), ("smooth", sm)]:
        total, y_only = jitter(seq, fps)
        m[f"jitter_{key}"] = total
        m[f"jitter_y_{key}"] = y_only

  
    for name, (a, b) in BONES.items():
        for key, seq in [("raw", raw), ("target", tgt), ("smooth", sm)]:
            m[f"bone_std_cm[{name}]_{key}"] = float(bone_len(seq, a, b).std() * 100)

    
    fig, ax = fig_problems(raw, t, base)
    finish_problem_fig(fig, ax, raw, t, fps)
    fig.savefig(os.path.join(REPORT_DIR, "fig1_problems.png"), dpi=150)
    plt.close(fig)

    fig = fig_before_after(raw, tgt, sm, t, fps, m)
    fig.savefig(os.path.join(REPORT_DIR, "fig2_before_after.png"), dpi=150)
    plt.close(fig)

    fig = fig_smoothing_zoom(tgt, sm, t, fps)
    fig.savefig(os.path.join(REPORT_DIR, "fig3_smoothing_zoom.png"), dpi=150)
    plt.close(fig)

    return m


def main():
    paths = sorted(glob(os.path.join(PROC_DIR, "*_raw.npy")))
    if not paths:
        print(f"No *_raw.npy found in {PROC_DIR}. Run p1_2_post_processing.py first.")
        return

    all_metrics = []
    for p in paths:
        base = os.path.basename(p)[: -len("_raw.npy")]
        print(f"Analyzing: {base}")
        all_metrics.append(analyze(base))

    df = pd.DataFrame(all_metrics)
    df.to_csv(os.path.join(REPORT_DIR, "metrics.csv"), index=False, encoding="utf-8-sig")

    with open(os.path.join(REPORT_DIR, "metrics.txt"), "w", encoding="utf-8") as f:
        for m in all_metrics:
            f.write("=" * 60 + "\n")
            for k, v in m.items():
                f.write(f"{k}: {v:.4f}\n" if isinstance(v, float) else f"{k}: {v}\n")

    m = all_metrics[0]
    print("\n===== Summary =====")
    for k, v in m.items():
        print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")
    print(f"\nSaved figures + metrics to: {REPORT_DIR}")


if __name__ == "__main__":
    main()
