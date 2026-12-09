from pathlib import Path
import cv2
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from src.fourier_mellin import (
    compute_fft_magnitude,
    compute_log_polar
)

OUTPUT_DIR = Path("results/fourier_mellin")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def plot_log_polar_transform(image, output_dir="results/fourier_mellin"):

    magnitude = compute_fft_magnitude(image)
    log_polar, radius = compute_log_polar(magnitude)

    cv2.imwrite(str(OUTPUT_DIR / "original.png"), image)

    plt.imsave(OUTPUT_DIR / "fft_magnitude.png", magnitude, cmap="gray")
    plt.imsave(OUTPUT_DIR / "log_polar.png", log_polar, cmap="gray")

    # generate combined visualization
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Original Image")

    axes[1].imshow(magnitude, cmap="gray")
    axes[1].set_title("Fourier Magnitude")

    axes[2].imshow(log_polar, cmap="gray")
    axes[2].set_title("Log-Polar Spectrum")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

if __name__ == "__main__":
    image = cv2.imread("data/test_image.png", cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError("Test image not found")
    
    plot_log_polar_transform(image, OUTPUT_DIR)

def plot_correlation_surface(correlation, output_path, expected_dx=None, expected_dy=None):

    height, width = correlation.shape

    # find strongest correlation peak
    peak_y, peak_x = np.unravel_index(np.argmax(correlation), correlation.shape)

    peak_dx = peak_x - width // 2
    peak_dy = peak_y - height // 2

    fig, ax = plt.subplots(figsize=(10, 8))

    im = ax.imshow(correlation, cmap="viridis", extent=[-width // 2 - 0.5, width // 2 - 0.5, height // 2 - 0.5, -height // 2 - 0.5], aspect="auto")

    # mark strongest peak
    ax.scatter(peak_dx, peak_dy, color="red", marker="x", s=100, label="Strongest peak")

    # mark expected peak, if provided!
    if expected_dx is not None and expected_dy is not None:

        ax.scatter(expected_dx, expected_dy, facecolors="none", edgecolors="white", s=150, linewidths=2, label="Expected peak")
    
    ax.set_xlabel("Log-radius displacement (pixels)")
    ax.set_ylabel("Angular displacement (pixels)")
    ax.set_title("Log-Polar Phase Correlation Surface")

    ax.legend()

    fig.colorbar(im, ax=ax, label="Correlation")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # save full correlation surface
    fig.savefig(output_path, dpi=300, bbox_inches="tight")

    # zoom into center of correlation surface
    ax.set_xlim(-15, 15)
    ax.set_ylim(15, -15)

    ax.set_title("Log-Polar Phase Correlation Surface (Zoomed)")

    zoom_path = output_path.with_name(
        output_path.stem + "_zoomed.png"
    )

    fig.savefig(zoom_path, dpi=300, bbox_inches="tight")

    plt.close(fig)

    print(f"Strongest peak dx: {peak_dx}")
    print(f"Strongest peak dy: {peak_dy}")
    print(f"Peak value: {correlation[peak_y, peak_x]:.6f}")

def plot_rmse_distribution(csv_path="results/fourier_mellin/benchmark.csv", output_dir="results/figures",):

    # load benchmark results
    df = pd.read_csv(csv_path)

    # retain completed registrations
    df = df[df["status"] == "completed"]

    # create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # extract RMSE values
    before = df["rmse_before"]
    after = df["rmse_after"]

    # plot RMSE distributions
    fig, ax = plt.subplots(figsize=(3.5, 3))

    # per https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.boxplot.html
    ax.boxplot([before, after], tick_labels=["Before", "Fourier-Mellin"], widths=0.5, showmeans=True)

    ax.set_yscale("log")
    ax.set_ylabel("Landmark RMSE (pixels)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    ax.legend(handles=[Line2D([0], [0], color="tab:orange", label="Median"),
                    Line2D([0], [0], color="tab:green", marker="^",
                    linestyle="None", label="Mean")], fontsize=8, loc="upper left")

    plt.tight_layout()

    fig.savefig(output_dir / "rmse_distribution.png", dpi=300, bbox_inches="tight")

    plt.close(fig)

def plot_rmse_cumulative(csv_path="results/fourier_mellin/benchmark.csv", output_dir="results/figures"):
    
     # load benchmark results
    df = pd.read_csv(csv_path)

    # retain completed registrations
    df = df[df["status"] == "completed"]

    # extract RMSE values
    before = df["rmse_before"]
    after = df["rmse_after"]

    fig, ax = plt.subplots(figsize=(3.5, 3))

    # sort RMSE values in ascending order
    before_sorted = np.sort(before)
    after_sorted = np.sort(after)

    # calculate cumulative percentages
    percentages = 100 * np.arange(1, len(before) + 1) / len(before)

    # plot cum. distributions
    ax.step(before_sorted, percentages, where="post", label="Before")
    ax.step(after_sorted, percentages, where="post", label="Fourier-Mellin")

    ax.set_xscale("log")
    ax.set_xlabel("Landmark RMSE threshold (pixels)")
    ax.set_ylabel("Image pairs (%)")
    ax.set_ylim(0, 100)

    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)

    plt.tight_layout()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "rmse_cumulative.png", dpi=300, bbox_inches="tight")

    plt.close(fig)

def plot_response_vs_rmse():

    df = pd.read_csv("results/fourier_mellin/benchmark.csv")

    df = df[df["status"] == "completed"]

    output_dir = Path("results/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(3.5, 3))

    # plot each scene separately
    for scene in df["scene"].unique():

        subset = df[df["scene"] == scene]

        ax.scatter(subset["response"], subset["rmse_after"], label=scene, s=15, alpha=0.8)

    ax.set_yscale("log")

    ax.set_xlabel("Phase correlation response")
    ax.set_ylabel("Landmark RMSE (pixels)")

    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=7)

    ax.axvline(x=0.05, color="black", linestyle="--", linewidth=0.8)
    ax.axhline(y=100, color="black", linestyle="--", linewidth=0.8)

    plt.tight_layout()

    fig.savefig(output_dir / "response_vs_rmse.png", dpi=300, bbox_inches="tight")

    plt.close(fig)

if __name__ == "__main__":
    # plot_rmse_distribution()
    # plot_rmse_cumulative()
    plot_response_vs_rmse()