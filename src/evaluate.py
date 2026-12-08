"""registration accuracy at UAV-TIRVis landmarks"""
import numpy as np
from src.utils import transform_points

SUCCESS_THRESH = None  # pixels

# transforms each IR landmark using estimates transformation and measure how far it lands from corresponding RGB landmark
# - H: transformation matrix mapping IR coordinates to visible coordinates
# - ir_pts: ground-truth thermal landmark coordinates
# - vis_pts : corresponding ground-truth visible landmark coordinates
def rmse(H, ir_pts, vis_pts):
    """
    ir_pts, vis_pts = Nx2 arrays of corresponding landmarks
    returns rmse (root-mean-square error) in pixels
    """
    if H is None:
        return np.inf
    vis_pts = np.asarray(vis_pts, dtype=np.float64).reshape(-1, 2)
    mapped = transform_points(H, ir_pts)
    if len(mapped) != len(vis_pts) or len(vis_pts) == 0:
        raise ValueError("ir_pts and vis_pts must be non-empty w the same # of points")
    dists_sq = np.sum((mapped - vis_pts) ** 2, axis=1)
    return float(np.sqrt(np.mean(dists_sq)))

def is_success(error, thresh=SUCCESS_THRESH):
    """returns true if error is below threshold"""
    if thresh is None:
        raise ValueError("error: threshold not set")
    return bool(error < thresh)