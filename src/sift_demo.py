"""
run SIFT + RANSAC on a few pairs and save visuals
run from the repo root:  python -m src.sift_demo
"""
from pathlib import Path

import cv2
import numpy as np

from src.spatial import register_with_info
from src.evaluate import rmse
from src.utils import warp_to_visible

DATA = Path("data/uav-tirvis-main")
OUT = Path("results/sift/demo")
PAIRS = ["Mountain/1", "Mountain/2", "MountainResort/1", "Seaside/14"]


def overlay(vis_img, ir_warped):
    """red = visible, green = warped IR (yellow where they agree)"""
    return cv2.merge([np.zeros_like(vis_img), ir_warped, vis_img])


def run_pair(name):
    folder = DATA / name
    ir = cv2.imread(str(folder / "T.JPG"), cv2.IMREAD_GRAYSCALE)
    vis = cv2.imread(str(folder / "V.JPG"), cv2.IMREAD_GRAYSCALE)
    ir_pts = np.loadtxt(folder / "points_thermal.txt")
    vis_pts = np.loadtxt(folder / "points_rgb.txt")

    H, info = register_with_info(ir, vis)
    error = rmse(H, ir_pts, vis_pts)

    print(f"{name:18s} kp_ir={len(info['kp_ir']):5d} kp_vis={len(info['kp_vis']):5d} "
          f"matches={len(info['matches']):4d} inliers={info['num_inliers']:4d} RMSE={error:8.1f} px")

    out = OUT / name.replace("/", "_")
    out.mkdir(parents=True, exist_ok=True)

    # match lines
    mask = info["inlier_mask"]
    draw = info["matches"] if mask is None else [m for m, keep in zip(info["matches"], mask.ravel()) if keep]
    matches_img = cv2.drawMatches(ir, info["kp_ir"], info["vis_small"], info["kp_vis"], draw, None,
                                  flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cv2.imwrite(str(out / "matches.jpg"), matches_img)

    # overlay at reduced size
    if H is not None:
        warped = warp_to_visible(ir, H, vis.shape)
        small = lambda img: cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / "overlay.jpg"), overlay(small(vis), small(warped)))


if __name__ == "__main__":
    for pair in PAIRS:
        run_pair(pair)
    print(f"\nimages saved to {OUT}")