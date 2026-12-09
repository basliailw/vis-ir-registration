from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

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

    fig.savefig(output_path, dpi=300, bbox_inches="tight")

    plt.close(fig)

    print(f"Strongest peak dx: {peak_dx}")
    print(f"Strongest peak dy: {peak_dy}")
    print(f"Peak value: {correlation[peak_y, peak_x]:.6f}")