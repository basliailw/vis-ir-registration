"""registration accuracy at UAV-TIRVis landmarks"""
import numpy as np
from src.utils import transform_points

SUCCESS_THRESH = None  # pixels

def rmse(H, ir_pts, vis_pts):
    """
    ir_pts, vis_pts = Nx2 arrays of corresponding landmarks
    returns rmse (root-mean-square error) in pixels
    """
    raise NotImplementedError


def is_success(error, thresh=SUCCESS_THRESH):
    """returns true if error is below threshold"""
    raise NotImplementedError