"""SIFT + RANSAC registration"""

import cv2
import numpy as np

RATIO = 0.0
RANSAC_THRESH = 5.0

def detect_and_describe(img):
    """
    img = grayscale image as a NumPy array
    returns keypoints/descriptors
    """
    raise NotImplementedError

def match_features(desc_ir, desc_vis, ration=RATIO):
    """
    returns list of good matches after ratio test
    """
    raise NotImplementedError

def estimate_homography(kp_ir, kp_vis, matches, thresh=RANSAC_THRESH):
    """
    returns H/inlier_mask. H is none if there are <4 matches
    """
    raise NotImplementedError

def register(ir_img, vis_img):
    """
    ir_img  = infrared image as a NumPy array
    vis_img =  visible image as a NumPy array
    returns a 3x3 NumPy array mapping IR pixel coordinates to visible pixel coordinates
    """
    # kp_ir, desc_ir = detect_and_describe(ir_img)
    # kp_vis, desc_vis = detect_and_describe(vis_img)
    # matches = match_features(desc_ir, desc_vis)
    # H, _ = estimate_homography(kp_ir, kp_vis, matches)
    # return H
    raise NotImplementedError