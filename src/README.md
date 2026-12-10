# Source Code

## Registration methods

`spatial.py`: Runs SIFT on three versions of each image (raw, CLAHE, gradient), pools the ratio-test matches, and fits a homography with RANSAC. `register(ir_img, vis_img)` returns a 3x3 matrix mapping IR coordinates to full-resolution visible coordinates.

`fourier_mellin.py`: Runs Fourier-Mellin to estimate rotation and uniform scale by phase-correlating the log-polar Fourier magnitude spectra. Correcting for rotation and scale allows for phase correlation to estimate remaining translation

## Other files

| File | Purpose |
|------|---------|
| `preprocessing.py` | Apply Fourier-Mellin processing with Sobel gradients |
| `utils.py` | Apply a 3x3 matrix to points or images |
| `evaluate.py` | RMSE at the dataset landmarks |
| `sift_benchmark.py` | Run each method on all pairs, save results CSV |
| `benchmark.py` | Produce the benchmark metrics for Fourier-Mellin approach |
| `sift_demo.py` | SIFT overlays for a few pairs |
| `freq_tests.py` | Intermediate and final test results for Fourier-Mellin |
| `freq_plots.py` | Plotting code for Fourier-Mellin figures, both for debugging and final report |
| `compare.py` | Side-by-side results table and chart |