"""helper functions that could be shared between spatial/frequency"""
import cv2
import numpy as np

def transform_points(H, pts):
    """
    pts = Nx2 array of IR pixel coordinates
    returns Nx2 array of the corresponding visible pixel coordinates
    """
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    if pts.shape[0] == 0:
        return np.empty((0, 2))
    H = np.asarray(H, dtype=np.float64)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)

def warp_to_visible(ir_img, H, vis_shape):
    """
    returns ir_img warped into the visible image's frame
    """
    h, w = vis_shape[:2]
    H = np.asarray(H, dtype=np.float64)
    return cv2.warpPerspective(ir_img, H, (w, h))