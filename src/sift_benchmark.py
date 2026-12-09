"""
run SIFT + RANSAC on every pair with landmarks and save results/sift/benchmark.csv
run from the repo root:  python -m src.sift_benchmark
"""
import csv
import time
from pathlib import Path

import cv2
import numpy as np

from src.spatial import register_with_info
from src.evaluate import rmse

DATA = Path("data/uav-tirvis-main")
OUT = Path("results/sift/benchmark.csv")

if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scene", "pair_id", "rmse", "runtime_seconds", "num_matches", "num_inliers"])
        for folder in sorted(p.parent for p in DATA.glob("*/*/points_rgb.txt")):
            ir = cv2.imread(str(folder / "T.JPG"), cv2.IMREAD_GRAYSCALE)
            vis = cv2.imread(str(folder / "V.JPG"), cv2.IMREAD_GRAYSCALE)

            # timed: preprocessing -> registration -> full-res coordinates
            start = time.perf_counter()
            H, info = register_with_info(ir, vis)
            runtime = time.perf_counter() - start

            error = rmse(H, np.loadtxt(folder / "points_thermal.txt"), np.loadtxt(folder / "points_rgb.txt"))
            writer.writerow([folder.parent.name, folder.name, error, runtime, info["num_matches"], info["num_inliers"]])
            print(f"{folder.parent.name}/{folder.name}: RMSE={error:.1f} px, {runtime:.2f}s")
    print(f"saved {OUT}")