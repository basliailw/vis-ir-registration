"""SIFT + RANSAC registration"""

import cv2
import numpy as np

RATIO = 0.0
RANSAC_THRESH = 5.0

def downscale_visible(vis_img, ir_shape):
    """
    shrinks the visible image to roughly the IR resolution (keeps aspect ratio)
    returns (vis_small, S) where S is the 3x3 matrix mapping full-res visible coords -> small coords
    """
    ir_h, ir_w = ir_shape[:2]
    vis_h, vis_w = vis_img.shape[:2]
    s = min(ir_w / vis_w, ir_h / vis_h)
    vis_small = cv2.resize(vis_img, (round(vis_w * s), round(vis_h * s)), interpolation=cv2.INTER_AREA)

    sx = vis_small.shape[1] / vis_w
    sy = vis_small.shape[0] / vis_h
    S = np.array([[sx, 0, (sx - 1) / 2],
                  [0, sy, (sy - 1) / 2],
                  [0, 0, 1]], dtype=np.float64)
    return vis_small, S

def preprocess(img):
    """
    img = grayscale image as a NumPy array
    returns the image used for SIFT
    """
    return img

def detect_and_describe(img):
    """
    img = grayscale image as a NumPy array
    returns keypoints/descriptors
    """
    sift = cv2.SIFT_create()
    return sift.detectAndCompute(img, None)

def match_features(desc_ir, desc_vis, ration=RATIO):
    """
    returns list of good matches after ratio test
    """
    if desc_ir is None or desc_vis is None or len(desc_ir) < 2 or len(desc_vis) < 2:
        return []
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc_ir, desc_vis, k=2)
    return [m for m, n in (p for p in knn if len(p) == 2) if m.distance < ratio * n.distance]

def estimate_homography(kp_ir, kp_vis, matches, thresh=RANSAC_THRESH):
    """
    returns H/inlier_mask. H is none if there are <4 matches
    """
    if len(matches) < 4:
        return None, None
    ir_pts = np.float32([kp_ir[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    vis_pts = np.float32([kp_vis[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    return cv2.findHomography(ir_pts, vis_pts, cv2.RANSAC, thresh)

def register_with_info(ir_img, vis_img):
    """
    same as register(), but also returns diagnostics for debugging/benchmarking
    """
    vis_small, S = downscale_visible(vis_img, ir_img.shape)
    kp_ir, desc_ir = detect_and_describe(preprocess(ir_img))
    kp_vis, desc_vis = detect_and_describe(preprocess(vis_small))
    matches = match_features(desc_ir, desc_vis)
    H_small, mask = estimate_homography(kp_ir, kp_vis, matches)
    info = {
        "kp_ir": kp_ir,
        "kp_vis": kp_vis,
        "matches": matches,
        "inlier_mask": mask,
        "num_inliers": int(mask.sum()) if mask is not None else 0,
        "vis_small": vis_small,
    }
    if H_small is None or info["num_inliers"] < MIN_INLIERS:
        return None, info
    H = np.linalg.inv(S) @ H_small
    return H, info

def register(ir_img, vis_img):
    """
    ir_img  = infrared image as a NumPy array
    vis_img =  visible image as a NumPy array
    returns a 3x3 NumPy array mapping IR pixel coordinates to visible pixel coordinates
    """
    H, _ = register_with_info(ir_img, vis_img)
    return H