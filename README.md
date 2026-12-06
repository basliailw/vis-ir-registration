# Visible-Infrared Image Registration

Final project for ECE 4580: Digital Image Processing

This work investigates two registration techniques for matching infrared and visible images. The camera information is not known.

- **Spatial domain:** SIFT and RANSAC based homography
- **Frequency domain:** Fourier-Mellin transform (rotation and scaling) and phase correlation (translation)

Both are analyzed using UAV-TIRVis ground truth data to determine registration error, success rate, and processing time.

**Authors:** Basliail Woldemichael, Daniel Ra

## Setup
1. `pip install -r requirements.txt`
2. Download UAV-TIRVis and place it in `data/` (not tracked by git).
    `git clone https://gitlab.cs.pub.ro/etti/dcae-public/arh/research/uav-tirvis.git data/uav-tirvis`

## Conventions
- Each method's `register(ir_img, vis_img)` returns a 3*3 matrix mapping IR coordinates to visible coordinates.

## NOTE TO DANIEL RA FROM BAS
I decided to take the SIFT side, If you'd rather do SIFT, I'm fine with switching. frequency branch is yours.