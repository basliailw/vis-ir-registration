from pathlib import Path
import csv
import numpy as np

from src.freq_tests import test_cross_modal_registration

def benchmark_fourier_mellin(dataset_path):

    dataset_path = Path(dataset_path)

    # discover all visible images
    rgb_paths = sorted(dataset_path.glob("*/*/V.JPG"))

    print(f"Found {len(rgb_paths)} visible images")

    if len(rgb_paths) == 0:
        raise ValueError("No images found in dataset")

    # create output directory
    output_dir = Path("results/fourier_mellin")
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "benchmark.csv"

    fieldnames = [
        "scene",
        "pair_id",
        "rmse_before",
        "rmse_after",
        "error_reduction_pct",
        "response",
        "runtime_seconds",
        "improved",
        "status",
        "estimated_angle",
        "estimated_scale",
        "rotation_scale_response",
        "selected_angle",
        "estimated_dx",
        "estimated_dy",
    ]

    with open(csv_path, "w", newline="") as csv_file:

        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()

        for i, rgb_path in enumerate(rgb_paths):

            pair_dir = rgb_path.parent

            ir_path = pair_dir / "T.JPG"
            rgb_points_path = pair_dir / "points_rgb.txt"
            ir_points_path = pair_dir / "points_thermal.txt"

            scene = pair_dir.parent.name
            pair_id = pair_dir.name

            print(f"\n[{i + 1}/{len(rgb_paths)}] {scene}/{pair_id}")

            # initialize result
            result = {
                "scene": scene,
                "pair_id": pair_id
            }

            # check that all required files exist
            if not ir_path.exists() or not rgb_points_path.exists() or not ir_points_path.exists():

                print("Missing required files")

                result["status"] = "missing_files"

                writer.writerow(result)
                csv_file.flush()

                continue

            try:

                registered, T, response, error_before, error_after, runtime, diagnostics = test_cross_modal_registration(
                    str(rgb_path),
                    str(ir_path),
                    save_results=False
                )

                if not np.isfinite(error_before) or not np.isfinite(error_after):
                    raise ValueError("Non-finite landmark RMSE")

                if error_before > 0:
                    improvement = 100 * (error_before - error_after) / error_before
                else:
                    improvement = np.nan

                result["rmse_before"] = error_before
                result["rmse_after"] = error_after
                result["error_reduction_pct"] = improvement
                result["response"] = response
                result["runtime_seconds"] = runtime
                result["improved"] = error_after < error_before
                result.update(diagnostics)
                result["status"] = "completed"

            except Exception as e:

                print(f"Registration failed: {e}")

                result["status"] = f"failed: {e}"

            writer.writerow(result)
            csv_file.flush()

    print(f"\nBenchmark complete")
    print(f"Results saved to {csv_path}")


if __name__ == "__main__":

    benchmark_fourier_mellin("data/uav-tirvis")