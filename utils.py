"""
Shared Computer Vision utilities for the CSE381/CSE5635 Portfolio Repository.
Author: Mohamed Hany Saleh Ahmed (MSA University)
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt


def load_image_rgb(path: str) -> np.ndarray:
    """Load an image from disk and return it in RGB uint8 format."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")
    bgr = cv2.imread(path)
    if bgr is None:
        raise ValueError(f"Failed to decode image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def resize_max_dim(img: np.ndarray, max_dim: int = 1024) -> np.ndarray:
    """Resize image preserving aspect ratio so its largest side <= max_dim."""
    h, w = img.shape[:2]
    scale = min(1.0, max_dim / max(h, w))
    if scale == 1.0:
        return img.copy()
    return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)


def show_side_by_side(images: list, titles: list, figsize: tuple = (14, 5), cmap: str = None) -> None:
    """Display multiple images side by side with titles."""
    n = len(images)
    fig, axes = plt.subplots(1, n, figsize=figsize)
    if n == 1:
        axes = [axes]
    for ax, img, title in zip(axes, images, titles):
        if img.ndim == 2:
            ax.imshow(img, cmap=cmap or "gray")
        else:
            ax.imshow(img)
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner points as [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(pts, dtype=np.float32)
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def warp_four_point(image: np.ndarray, pts: np.ndarray, out_size: tuple = None) -> np.ndarray:
    """Apply perspective warp to rectify a quadrilateral region."""
    rect = order_quad_points(pts)
    tl, tr, br, bl = rect
    if out_size is None:
        width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
        height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
    else:
        width, height = out_size
    dst = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (width, height))
