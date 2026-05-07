"""3D point cloud reconstruction from RGB + monocular depth.

The webcam has no calibration data, so we approximate the camera intrinsics
assuming a typical 70 deg horizontal field-of-view. MiDaS gives us relative
inverse depth (disparity), which we invert into a relative Z axis. The
resulting point cloud is geometrically correct in shape but in arbitrary
scale (no metric meters).
"""
import threading
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def project_to_3d(rgb_frame: np.ndarray, depth_map: np.ndarray):
    """Convert (RGB, depth) into per-pixel 3D points + colors.

    rgb_frame: (H, W, 3) uint8 in RGB order.
    depth_map: (H, W) float32 in [0, 255] (MiDaS disparity convention,
               higher = closer to the camera).

    Returns (points, colors), both shape (H*W, 3).
    """
    h, w = depth_map.shape[:2]

    # Approximate pinhole intrinsics for a generic 70 deg FOV webcam
    fx = fy = 0.7 * w
    cx, cy = w / 2.0, h / 2.0

    # MiDaS disparity -> relative depth via reciprocal, clipped to a
    # reasonable indoor range so a few outlier pixels don't stretch the cloud.
    disparity = np.clip(depth_map.astype(np.float32) / 255.0, 0.05, 1.0)
    z = np.clip(1.0 / disparity, 1.0, 20.0)

    u, v = np.meshgrid(np.arange(w, dtype=np.float32),
                       np.arange(h, dtype=np.float32))
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy

    points = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    colors = rgb_frame.reshape(-1, 3)
    return points, colors


class PointCloudAccumulator:
    """Accumulates points across frames with voxel-grid downsampling."""

    def __init__(self,
                 voxel_size: float = 0.05,
                 max_points: int = 500_000,
                 points_per_frame: int = 30_000):
        self._voxel_size = voxel_size
        self._max_points = max_points
        self._points_per_frame = points_per_frame
        self._points = np.empty((0, 3), dtype=np.float32)
        self._colors = np.empty((0, 3), dtype=np.uint8)
        self._lock = threading.Lock()

    def add(self, points: np.ndarray, colors: np.ndarray) -> None:
        # Drop the long-tail outliers and randomly subsample so each frame
        # contributes a manageable number of points.
        if len(points) > self._points_per_frame:
            idx = np.random.choice(len(points),
                                   self._points_per_frame, replace=False)
            points = points[idx]
            colors = colors[idx]

        with self._lock:
            self._points = np.vstack([self._points, points.astype(np.float32)])
            self._colors = np.vstack([self._colors, colors.astype(np.uint8)])
            if len(self._points) > self._max_points:
                self._voxel_downsample_locked()

    def _voxel_downsample_locked(self) -> None:
        if len(self._points) == 0:
            return
        keys = np.floor(self._points / self._voxel_size).astype(np.int32)
        _, unique_idx = np.unique(keys, axis=0, return_index=True)
        self._points = self._points[unique_idx]
        self._colors = self._colors[unique_idx]

    def reset(self) -> None:
        with self._lock:
            self._points = np.empty((0, 3), dtype=np.float32)
            self._colors = np.empty((0, 3), dtype=np.uint8)

    def count(self) -> int:
        with self._lock:
            return len(self._points)

    def save_ply(self, path: str, remove_outliers: bool = True) -> int:
        with self._lock:
            self._voxel_downsample_locked()
            points = self._points.copy()
            colors = self._colors.copy()

        if remove_outliers and len(points) > 100:
            points, colors = _statistical_outlier_removal(points, colors)

        n = len(points)
        if n == 0:
            return 0

        # Binary little-endian PLY for compactness and speed.
        record = np.empty(n, dtype=[
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("red", "u1"), ("green", "u1"), ("blue", "u1"),
        ])
        record["x"] = points[:, 0]
        record["y"] = points[:, 1]
        record["z"] = points[:, 2]
        record["red"] = colors[:, 0]
        record["green"] = colors[:, 1]
        record["blue"] = colors[:, 2]

        header = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            f"element vertex {n}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n"
        )

        Path(path).write_bytes(header.encode("ascii") + record.tobytes())
        return n


def _statistical_outlier_removal(points: np.ndarray, colors: np.ndarray,
                                  k: int = 20, std_ratio: float = 2.0):
    """Drop points whose mean distance to k nearest neighbours is an outlier.

    For each point we compute the average distance to its k nearest neighbours.
    Points whose average is more than std_ratio standard deviations above the
    global mean are dropped. This cleans up the "floating mist" of stray
    points around the cloud's surface.
    """
    tree = cKDTree(points)
    # k+1 because the first hit is the point itself (distance 0)
    dists, _ = tree.query(points, k=k + 1)
    mean_dists = dists[:, 1:].mean(axis=1)

    threshold = mean_dists.mean() + std_ratio * mean_dists.std()
    mask = mean_dists < threshold
    return points[mask], colors[mask]
