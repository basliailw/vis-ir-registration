from pathlib import Path
import cv2
import numpy as np
import matplotlib.pyplot as plt
import time

from src.fourier_mellin import *
from src.preprocessing import *
from src.freq_plots import *
from src.evaluate import *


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
    registered, estimated_T, response, _ = register_fourier_mellin(reference, moving)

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
    axes[0].set_title("(a) Reference")

    axes[1].imshow(moving, cmap="gray")
    axes[1].set_title("(b) Misaligned")

    axes[2].imshow(registered, cmap="gray")
    axes[2].set_title("(c) Registered")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()

    fig.savefig(output_dir / "comparison.png", dpi=300, bbox_inches="tight")

    plt.close(fig)

    return registered, estimated_T, response

def test_cross_modal_registration(rgb_path, ir_path, save_results=True):

    # load images
    reference = cv2.imread(rgb_path, cv2.IMREAD_GRAYSCALE)
    moving = cv2.imread(ir_path, cv2.IMREAD_GRAYSCALE)

    if reference is None or moving is None:
        raise ValueError("Failed to load image pair")
    
    rgb_shape = reference.shape

    print(f"RGB dimensions: {reference.shape}")
    print(f"IR dimensions: {moving.shape}")

    height, width = moving.shape

    start_time = time.perf_counter()

    # resize RGB while preserving aspect ratio
    resized_rgb, scale, = resize_image(reference, width, height)

    # compute gradient magnitudes BEFORE padding
    reference_gradient = compute_gradient_magnitude(resized_rgb)
    moving_gradient = compute_gradient_magnitude(moving)

    # pad RGB intensity and gradient images
    reference, left, top = pad_image(resized_rgb, width, height)
    reference_gradient, _, _ = pad_image(reference_gradient, width, height)

    # estimate transformation using gradient magnitudes
    _, T, response, diagnostics = register_fourier_mellin(reference_gradient, moving_gradient)

    # construct RGB preprocessing transformation
    P = get_preprocessing_transform(rgb_shape, resized_rgb.shape, left, top )

    # convert transformation to original RGB coordinates
    T_original = np.linalg.inv(P) @ T

    runtime = time.perf_counter() - start_time

    # load ground-truth landmarks
    rgb_points_path = Path(rgb_path).parent / "points_rgb.txt"
    ir_points_path = Path(ir_path).parent / "points_thermal.txt"

    rgb_points = np.loadtxt(rgb_points_path)
    ir_points = np.loadtxt(ir_points_path)

    # calculate landmark RMSE
    error = rmse(T_original, ir_points, rgb_points)

    print(f"Landmark RMSE: {error:.2f} pixels")

    # calculate error before registration
    T_before = np.linalg.inv(P)

    error_before = rmse(T_before, ir_points, rgb_points)

    if error_before > 0:
        improvement = 100 * (error_before - error) / error_before
    else:
        improvement = np.nan

    print(f"RMSE before registration: {error_before:.2f} pixels")
    print(f"RMSE after registration: {error:.2f} pixels")
    print(f"Error reduction: {improvement:.2f}%")

    # apply estimated transformation to original IR image
    registered = cv2.warpAffine(moving, T[:2], (width, height))

    print("\nEstimated transformation:")
    print(T)
    print(f"\nResponse: {response:.4f}")

    if save_results:
        # generate overlays
        before = cv2.addWeighted(reference, 0.5, moving, 0.5, 0)
        after = cv2.addWeighted(reference, 0.5, registered, 0.5, 0)

        # create output directory
        output_dir = Path("results/fourier_mellin/cross_modal_gradient")
        output_dir.mkdir(parents=True, exist_ok=True)

        # save individual images
        cv2.imwrite(str(output_dir / "reference.png"), reference)
        cv2.imwrite(str(output_dir / "moving.png"), moving)
        cv2.imwrite(str(output_dir / "registered.png"), registered)
        cv2.imwrite(str(output_dir / "before.png"), before)
        cv2.imwrite(str(output_dir / "after.png"), after)

        # generate comparison figure
        fig = plt.figure(figsize=(9, 5))

        gs = fig.add_gridspec(2, 6)

        axes = [
            fig.add_subplot(gs[0, 0:2]),
            fig.add_subplot(gs[0, 2:4]),
            fig.add_subplot(gs[0, 4:6]),
            fig.add_subplot(gs[1, 1:3]),
            fig.add_subplot(gs[1, 3:5])
        ]

        images = [reference, moving, registered, before, after]

        titles = [
            "(a) Visible",
            "(b) Thermal",
            "(c) Registered thermal",
            "(d) Before registration",
            "(e) After registration"
        ]

        for ax, image, title in zip(axes, images, titles):
            ax.imshow(image, cmap="gray")
            ax.set_title(title, fontsize=10)
            ax.axis("off")

        fig.subplots_adjust(hspace=0.12, wspace=0.05)

        fig.savefig(
            output_dir / "comparison.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

    return registered, T_original, response, error_before, error, runtime, diagnostics

def test_translation_only(rgb_path, ir_path, angle, scale):

    reference = cv2.imread(rgb_path, cv2.IMREAD_GRAYSCALE)
    moving = cv2.imread(ir_path, cv2.IMREAD_GRAYSCALE)

    if reference is None or moving is None:
        raise ValueError("Failed to load image pair")

    height, width = moving.shape

    # perform normal preprocessing
    resized_rgb, _ = resize_image(reference, width, height)

    reference_gradient = compute_gradient_magnitude(resized_rgb)
    moving_gradient = compute_gradient_magnitude(moving)

    reference_gradient, _, _ = pad_image(reference_gradient, width, height)

    # apply known rotation and scale
    center = (width / 2, height / 2)

    T_rs = cv2.getRotationMatrix2D(center, angle, scale)

    corrected = cv2.warpAffine(moving_gradient, T_rs, (width, height))

    # estimate remaining translation
    dx, dy, response = estimate_translation(reference_gradient, corrected)

    print(f"Provided angle: {angle:.4f}")
    print(f"Provided scale: {scale:.4f}")
    print(f"Estimated dx: {dx:.4f}")
    print(f"Estimated dy: {dy:.4f}")
    print(f"Response: {response:.4f}")

    return dx, dy, response

def test_log_polar_correlation(rgb_path, ir_path, output_path, expected_angle=None, expected_scale=None):
    
    ## step 1: load and preprocess image
    
    reference = cv2.imread(rgb_path, cv2.IMREAD_GRAYSCALE)
    moving = cv2.imread(ir_path, cv2.IMREAD_GRAYSCALE)

    if reference is None or moving is None:
        raise ValueError("Failed to load image pair")
    
    height, width = moving.shape

    # normal preprocessing
    resized_rgb, _ = resize_image(reference, width, height)

    reference_gradient = compute_gradient_magnitude(resized_rgb)
    moving_gradient = compute_gradient_magnitude(moving)

    reference_gradient, _, _, = pad_image(reference_gradient, width, height)
    
    ## compute Fourier magnitudes and log-polar representations

    # compute Fourier magnitudes
    reference_magnitude = compute_fft_magnitude(reference_gradient)
    moving_magnitude = compute_fft_magnitude(moving_gradient)

    # convert to log-polar coords
    reference_polar, radius = compute_log_polar(reference_magnitude)
    moving_polar, _ = compute_log_polar(moving_magnitude)

    ## compute phase correlation surface
    # REMEMBER that cv2.phaseCorrelate() does this already but does not show the full picture

    # compute phase correlation surfac
    correlation = compute_phase_correlation_surface(reference_polar, moving_polar)

    cv_dx, cv_dy, cv_response = estimate_translation(reference_polar, moving_polar)

    print(f"OpenCV dx: {cv_dx:.4f}")
    print(f"OpenCV dy: {cv_dy:.4f}")
    print(f"OpenCV response: {cv_response:.6f}")

    ## calculate log-polar scaling constant

    polar_height, polar_width = reference_polar.shape

    k_log = polar_width / np.log(radius)

    ## determine where correct peak should appear

    expected_dx = None
    expected_dy = None

    # convert expected rotation and scale to log-polar displacement
    if expected_angle is not None and expected_scale is not None:

        expected_dx = -k_log * np.log(expected_scale)
        expected_dy = -expected_angle * polar_height / 360

        print(f"Expected log-polar dx: {expected_dx:.4f}")
        print(f"Expected log-polar dy: {expected_dy:.4f}")

     # visualize correlation surface
    plot_correlation_surface(correlation, output_path, expected_dx, expected_dy)

    # convert strongest peak to rotation and scale
    peak_y, peak_x = np.unravel_index(np.argmax(correlation), correlation.shape)

    dx = peak_x - polar_width // 2
    dy = peak_y - polar_height // 2

    angle = -dy * 360 / polar_height
    scale = np.exp(-dx / k_log)

    print(f"Peak angle: {angle:.4f}")
    print(f"Peak scale: {scale:.4f}")

    center_x = polar_width // 2
    center_y = polar_height // 2

    print("\nCorrelation values at dy = 0:")

    for dx in range(-10, 11):

        value = correlation[center_y, center_x + dx]

        print(f"dx = {dx:3d}: {value:.6f}")

    return correlation

if __name__ == "__main__":

    # identity test
    test_rotation_scale("data/test_image.png", angle=0, scale=1.0)

    # rotation only
    test_rotation_scale("data/test_image.png", angle=30, scale=1.0)

    # scaling only
    test_rotation_scale("data/test_image.png", angle=0, scale=1.2)

    # combined rotation and scaling
    test_rotation_scale("data/test_image.png", angle=30, scale=1.2)

    # # complete registration
    # test_registration("data/test_image.png", angle=30, scale=1.2, tx=30, ty=20)

    # test complete registration with real data
    # test_cross_modal_registration(rgb_path="data/uav-tirvis/Mountain/1/V.JPG", ir_path="data/uav-tirvis/Mountain/1/T.JPG")

    # test_translation_only(rgb_path="data/uav-tirvis/Mountain/3/V.JPG", ir_path="data/uav-tirvis/Mountain/3/T.JPG", angle=-0.114, scale=0.9081)

    # # observed failed registration
    # test_log_polar_correlation(
    #     rgb_path="data/uav-tirvis/Mountain/3/V.JPG",
    #     ir_path="data/uav-tirvis/Mountain/3/T.JPG",
    #     output_path="results/fourier_mellin/correlation/mountain_3.png",
    #     expected_angle=-0.114,
    #     expected_scale=0.9081
    # )

    # # successful registration
    # # successful registration
    # test_log_polar_correlation(
    #     rgb_path="data/uav-tirvis/Mountain/1/V.JPG",
    #     ir_path="data/uav-tirvis/Mountain/1/T.JPG",
    #     output_path="results/fourier_mellin/correlation/mountain_1.png"
    # )