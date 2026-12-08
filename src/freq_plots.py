from pathlib import Path
import cv2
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