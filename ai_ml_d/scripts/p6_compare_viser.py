
import os
import sys
from glob import glob

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

PROC_DIR = os.path.join(ROOT, "data", "processed")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "target"
    raws = sorted(glob(os.path.join(PROC_DIR, "*_raw.npy")))
    if not raws:
        print("No *_raw.npy found. Run p1_2_post_processing.py first.")
        return
    base = os.path.basename(raws[0])[: -len("_raw.npy")]

    if mode == "smooth":
        a = np.load(os.path.join(PROC_DIR, base + "_target.npy"))
        b = np.load(os.path.join(PROC_DIR, base + "_smooth.npy"))
        print("LEFT: height-corrected  |  RIGHT: smoothed")
    else:
        a = np.load(os.path.join(PROC_DIR, base + "_raw.npy"))
        b = np.load(os.path.join(PROC_DIR, base + "_target.npy"))
        print("LEFT: raw  |  RIGHT: height-corrected")

    vis = PoseViser(fps=30)
    vis.play_two_sequences(a, b, offset=1.5)


if __name__ == "__main__":
    main()
