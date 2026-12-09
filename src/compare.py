"""
compare SIFT and Fourier-Mellin on the pairs both methods ran
run from the repo root:  python -m src.compare
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

SIFT_CSV = Path("results/sift/benchmark.csv")
FM_CSV = Path("results/fourier_mellin/benchmark.csv")
OUT = Path("results/comparison")
SUCCESS_THRESH = 50  # pixels

if __name__ == "__main__":
    sift = {(r["scene"], r["pair_id"]): r for r in csv.DictReader(open(SIFT_CSV))}
    fm = {(r["scene"], r["pair_id"]): r for r in csv.DictReader(open(FM_CSV)) if r["status"] == "completed"}
    pairs = sorted(sift.keys() & fm.keys())

    results = {
        "SIFT + RANSAC": (np.array([float(sift[p]["rmse"]) for p in pairs]),
                          np.array([float(sift[p]["runtime_seconds"]) for p in pairs])),
        "Fourier-Mellin": (np.array([float(fm[p]["rmse_after"]) for p in pairs]),
                           np.array([float(fm[p]["runtime_seconds"]) for p in pairs])),
    }

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "pairs", "median_rmse_px", f"success_under_{SUCCESS_THRESH}px_pct", "mean_runtime_s"])
        for name, (err, runtime) in results.items():
            row = [name, len(err), np.median(err), 100 * np.mean(err < SUCCESS_THRESH), np.mean(runtime)]
            writer.writerow(row)
            print(f"{name:15s} pairs={row[1]} median={row[2]:.1f}px success={row[3]:.0f}% runtime={row[4]:.2f}s")

    thresholds = np.arange(301)
    plt.figure(figsize=(5, 3.5))
    for name, (err, _) in results.items():
        plt.plot(thresholds, [100 * np.mean(err < t) for t in thresholds], label=name)
    plt.axvline(SUCCESS_THRESH, color="gray", linestyle="--", linewidth=1)
    plt.xlabel("RMSE threshold (px)")
    plt.ylabel("Pairs registered (%)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "success_vs_threshold.png", dpi=200)
    print(f"saved to {OUT}")