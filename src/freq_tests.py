from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt

from src.fourier_mellin import estimate_rotation_scale
from src.fourier_mellin import register_fourier_mellin
from src.freq_plots import plot_log_polar_transform


def test_rotation_scale(image_path, angle=30, scale=1.2):

    reference = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if reference is None:
        raise FileNotFoundError(f"Failed to load image: {image_path}")

    height, width = reference.shape
    center = (width / 2, height / 2)

    # generate known transformation
    T = cv2.getRotationMatrix2D(center, angle, scale)

    moving = cv2.warpAffine(reference, T, (width, height))

    # Estimate corrective transformation
    estimated_angle, estimated_scale, response = (estimate_rotation_scale(reference, moving))

    print(f"Expected angle: {-angle:.2f}")
    print(f"Estimated angle: {estimated_angle:.2f}")

    print(f"Expected scale: {1 / scale:.4f}")
    print(f"Estimated scale: {estimated_scale:.4f}")

    print(f"Response: {response:.4f}")

    # Save intermediate representations
    plot_log_polar_transform(reference, "results/fourier_mellin/reference")
    plot_log_polar_transform(moving, "results/fourier_mellin/moving")

    return estimated_angle, estimated_scale, response

# testing the end-to-end registration scheme
def test_registration(image_path, angle=30, scale=1.2, tx=30, ty=20):
    
    reference = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if reference is None:
        raise FileNotFoundError(image_path)

    height, width = reference.shape
    center = (width / 2, height / 2)

    # generate known rotation and scale
    T = cv2.getRotationMatrix2D(center, angle, scale)

    # introduce translation
    T[0, 2] += tx
    T[1, 2] += ty

    # generate synthetically misaligned image
    moving = cv2.warpAffine(reference, T, (width, height))

    # perform Fourier-Mellin registration
    registered, estimated_T, response = (register_fourier_mellin(reference, moving))

    # compute expected corrective transformation
    T = np.vstack([T, [0, 0, 1]])
    expected_T = np.linalg.inv(T)

    print("Expected transformation:")
    print(expected_T)

    print("\nEstimated transformation:")
    print(estimated_T)

    print(f"\nResponse: {response:.4f}")

    # save results
    output_dir = Path("results/fourier_mellin/registration")

    output_dir.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(output_dir / "reference.png"), reference)
    cv2.imwrite(str(output_dir / "moving.png"), moving)
    cv2.imwrite(str(output_dir / "registered.png"), registered)

    # generate comparison figure
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(reference, cmap="gray")
    axes[0].set_title("Reference")

    axes[1].imshow(moving, cmap="gray")
    axes[1].set_title("Misaligned")

    axes[2].imshow(registered, cmap="gray")
    axes[2].set_title("Registered")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()

    fig.savefig(output_dir / "comparison.png", dpi=300, bbox_inches="tight")

    plt.close(fig)

    return registered, estimated_T, response


if __name__ == "__main__":

    # identity test
    test_rotation_scale("data/test_image.png", angle=0, scale=1.0)

    # rotation only
    test_rotation_scale("data/test_image.png", angle=30, scale=1.0)

    # scaling only
    test_rotation_scale("data/test_image.png", angle=0, scale=1.2)

    # combined rotation and scaling
    test_rotation_scale("data/test_image.png", angle=30, scale=1.2)

    # complete registration
    test_registration("data/test_image.png", angle=30, scale=1.2, tx=30, ty=20)