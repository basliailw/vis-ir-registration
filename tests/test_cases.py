"""
tests using made-up data (currently only the helper functions in src/utils.py and src/evaluate.py)
"""
import numpy as np

from src.utils import transform_points, warp_to_visible
from src.evaluate import rmse, is_success

def translation(tx, ty):
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float64)

PTS = np.array([[0, 0], [10, 20], [100, 50], [320, 256]], dtype=np.float64)

def test_identity():
    assert np.allclose(transform_points(np.eye(3), PTS), PTS)

def test_translation():
    assert np.allclose(transform_points(translation(5, -3), PTS), PTS + [5, -3])

def test_perspective():
    H = np.array([[1.1, 0.05, 12], [-0.02, 0.95, -7], [1e-4, 2e-4, 1]])
    homog = np.hstack([PTS, np.ones((len(PTS), 1))]) @ H.T
    expected = homog[:, :2] / homog[:, 2:]
    assert np.allclose(transform_points(H, PTS), expected)

def test_rmse_exact():
    H = translation(5, -3)
    assert rmse(H, PTS, PTS + [5, -3]) < 1e-9

def test_rmse_known_error():
    assert np.isclose(rmse(translation(3, 4), PTS, PTS), 5.0)

def test_rmse_failed_registration():
    assert rmse(None, PTS, PTS) == np.inf

def test_is_success():
    assert is_success(2.0, thresh=5)
    assert not is_success(7.0, thresh=5)
    assert not is_success(np.inf, thresh=5)

def test_warp_moves_pixel():
    ir = np.zeros((50, 60), dtype=np.uint8)
    ir[20, 10] = 255
    out = warp_to_visible(ir, translation(5, 3), (80, 100))
    assert out.shape == (80, 100)
    y, x = np.unravel_index(np.argmax(out), out.shape)
    assert (x, y) == (15, 23)

if __name__ == "__main__":
    tests = [f for name, f in sorted(globals().items()) if name.startswith("test_")]
    for t in tests:
        t()
        print(f"passed  {t.__name__}")
    print(f"\nall {len(tests)} tests passed")