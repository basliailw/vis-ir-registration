"""helper functions that could be shared between spatial/frequency"""
import cv2
import numpy as np


def transform_points(H, pts):
    """
    pts = Nx2 array of IR pixel coordinates
    returns Nx2 array of the corresponding visible pixel coordinates
    """
    raise NotImplementedError


def warp_to_visible(ir_img, H, vis_shape):
    """
    returns ir_img warped into the visible image's frame
    """
    raise NotImplementedError