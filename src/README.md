# Source Code

## Registration methods

`spatial.py`: Runs SIFT on three versions of each image (raw, CLAHE, gradient), pools the ratio-test matches, and fits a homography with RANSAC. `register(ir_img, vis_img)` returns a 3x3 matrix mapping IR coordinates to full-resolution visible coordinates.

`fourier_mellin.py`: 

## Other files

| File | Purpose |
|------|---------|
| `preprocessing.py` | - |
| `utils.py` | Apply a 3x3 matrix to points or images |
| `evaluate.py` | RMSE at the dataset landmarks |
| `sift_benchmark.py` | Run each method on all pairs, save results CSV |
| `benchmark.py` | - |
| `sift_demo.py` | SIFT overlays for a few pairs |
| `freq_tests.py` | - |
| `freq_plots.py` | - |
| `compare.py` | Side-by-side results table and chart |