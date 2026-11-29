"""Small, inspectable optical-flow calculations for the teaching UI.

FaceGuard's production tracker uses OpenCV's pyramidal Lucas-Kanade routine in
``core/tracking.py``. These functions expose the first-order equations behind
it; they do not change the redaction pipeline.
"""

from __future__ import annotations

import cv2
import numpy as np


def gradients(previous: np.ndarray, current: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return spatial gradients at the temporal midpoint and change per frame.

    Sobel's 3x3 derivative is divided by eight so a linear intensity ramp has
    its expected intensity-per-pixel slope. The temporal difference is taken
    at fixed pixel coordinates, not along a moving point.
    """
    if previous.ndim != 2 or previous.shape != current.shape:
        raise ValueError("Expected two grayscale frames with the same shape")
    a = previous.astype(np.float32)
    b = current.astype(np.float32)
    midpoint = (a + b) * 0.5
    ix = cv2.Sobel(midpoint, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8)
    iy = cv2.Sobel(midpoint, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8)
    return ix, iy, b - a


def constraint_residual(
    ix: np.ndarray, iy: np.ndarray, it: np.ndarray, u: float, v: float
) -> np.ndarray:
    """Signed first-order brightness-constancy residual, in intensity/frame."""
    return ix * u + iy * v + it


def window_flow(
    ix: np.ndarray, iy: np.ndarray, it: np.ndarray, x: int, y: int, radius: int = 10
) -> tuple[tuple[float, float] | None, tuple[float, float]]:
    """Solve the local Lucas-Kanade least-squares equations in one window.

    Return (flow, structure-tensor eigenvalues). A nearly singular tensor
    means the window cannot constrain both motion components (aperture
    problem), so flow is None instead of an arbitrary least-squares answer.
    """
    if ix.shape != iy.shape or ix.shape != it.shape or ix.ndim != 2:
        raise ValueError("Gradient arrays must be equally sized 2D images")
    h, w = ix.shape
    x0, x1 = max(0, x - radius), min(w, x + radius + 1)
    y0, y1 = max(0, y - radius), min(h, y + radius + 1)
    a = np.column_stack((ix[y0:y1, x0:x1].ravel(), iy[y0:y1, x0:x1].ravel()))
    b = -it[y0:y1, x0:x1].ravel()
    tensor = a.T @ a
    eigenvalues = np.linalg.eigvalsh(tensor)
    small, large = (float(eigenvalues[0]), float(eigenvalues[1]))
    if large < 1e-6 or small / large < 0.01:
        return None, (small, large)
    u, v = np.linalg.lstsq(a, b, rcond=None)[0]
    return (float(u), float(v)), (small, large)


def demo_frame(kind: str, size: int = 192) -> np.ndarray:
    """Deterministic grayscale texture or a single straight edge."""
    if kind == "Edge":
        row = np.linspace(30, 220, size, dtype=np.float32)
        row = np.clip((row - 80) * 4 + 30, 30, 220)
        return np.tile(row, (size, 1)).astype(np.uint8)
    if kind != "Texture":
        raise ValueError(f"Unknown pattern: {kind}")
    rng = np.random.default_rng(24)
    noise = rng.integers(0, 256, (size // 6, size // 6), dtype=np.uint8)
    image = cv2.resize(noise, (size, size), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(image, (5, 5), 0)


def moved_frame(frame: np.ndarray, u: float, v: float, brightness: int = 0) -> np.ndarray:
    """Translate a frame and optionally change illumination everywhere."""
    h, w = frame.shape
    transform = np.float32([[1, 0, u], [0, 1, v]])
    moved = cv2.warpAffine(frame, transform, (w, h), flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT)
    return np.clip(moved.astype(np.int16) + brightness, 0, 255).astype(np.uint8)
