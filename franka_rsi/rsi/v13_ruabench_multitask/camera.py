"""Public external pinhole camera, expressed in the Panda base frame.

At the capture resolution +Y points to the right. Use pixel centers when
measuring object boundaries. All vision code operates at this resolution.
"""

import math

import cv2
import numpy as np

PANDA_BASE = (-0.56, 0.0, 0.852)
CAM_EYE = np.array([1.91, 0.0, 0.698])
CAM_TGT = np.array([0.41, 0.0, 0.198])
VFOV_DEG = 42.0
WIDTH, HEIGHT = 640, 480
_F = HEIGHT / (2 * math.tan(math.radians(VFOV_DEG / 2)))
_FORWARD = CAM_TGT - CAM_EYE
_FORWARD /= np.linalg.norm(_FORWARD)
_UP = np.cross([0.0, 1.0, 0.0], _FORWARD)


def normalized_rgb(rgb: np.ndarray) -> np.ndarray:
    image = np.asarray(rgb, dtype=np.uint8)
    if image.ndim != 3 or image.shape[-1] < 3:
        raise ValueError("Expected HxWx3 RGB image")
    image = image[..., :3]
    if image.shape[:2] != (HEIGHT, WIDTH):
        return cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    return image


def project(x: float, y: float, z: float) -> tuple[float, float]:
    """Project a base-frame point in metres to external (column, row)."""
    delta = (x, y, z) - CAM_EYE
    depth = float(delta @ _FORWARD)
    if depth <= 0:
        raise ValueError("Point is behind camera")
    return WIDTH / 2 + _F * y / depth, HEIGHT / 2 - _F * float(delta @ _UP) / depth


def unproject(u: float, v: float, z: float) -> tuple[float, float]:
    """Intersect the viewing ray with a horizontal plane in the base frame."""
    ray = _FORWARD + ((HEIGHT / 2 - v) / _F) * _UP
    if ray[2] >= -1e-8:
        raise ValueError("Pixel is above horizon")
    depth = (z - CAM_EYE[2]) / ray[2]
    return float(CAM_EYE[0] + depth * ray[0]), float(depth * (u - WIDTH / 2) / _F)
