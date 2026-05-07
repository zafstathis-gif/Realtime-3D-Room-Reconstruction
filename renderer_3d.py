import time
from typing import Optional, Tuple

import cv2
import numpy as np


class PointCloudVisualizer:
    def __init__(self, window_name: str = "3D Room Reconstruction", width: int = 1280, height: int = 720):
        self._window_name = window_name
        self._target_w = width
        self._target_h = height
        self._last_ts = time.perf_counter()
        self._fps = 0.0

        cv2.namedWindow(self._window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self._window_name, width, height)

    def update(self, rgb_image: np.ndarray, depth_image: np.ndarray,
               point_count: Optional[int] = None,
               status: Optional[str] = None) -> Tuple[bool, int]:
        """Draw the side-by-side view and read one keypress.

        Returns (alive, key) where alive=False signals quit (q/Esc).
        key is the ord() of the pressed key, or 255 if none.
        """
        now = time.perf_counter()
        self._fps = 1.0 / max(now - self._last_ts, 1e-6)
        self._last_ts = now

        depth_uint8 = np.clip(depth_image, 0, 255).astype(np.uint8)
        depth_color = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_TURBO)
        rgb_bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)

        panel_h = self._target_h
        panel_w = self._target_w // 2
        rgb_panel = cv2.resize(rgb_bgr, (panel_w, panel_h))
        depth_panel = cv2.resize(depth_color, (panel_w, panel_h))

        self._draw_overlay(rgb_panel, f"RGB  |  {self._fps:.1f} FPS", (10, 34))

        depth_label = "Depth"
        if point_count is not None:
            depth_label += f"  |  Cloud: {point_count:,} pts"
        self._draw_overlay(depth_panel, depth_label, (10, 34))
        self._draw_overlay(depth_panel, "s=save  r=reset  q=quit", (10, panel_h - 14), scale=0.55)

        if status:
            self._draw_overlay(rgb_panel, status, (10, panel_h - 14), scale=0.55)

        cv2.imshow(self._window_name, np.hstack([rgb_panel, depth_panel]))

        key = cv2.waitKey(1) & 0xFF
        alive = key not in (ord("q"), 27)
        return alive, key

    def close(self) -> None:
        cv2.destroyWindow(self._window_name)

    @staticmethod
    def _draw_overlay(panel: np.ndarray, text: str, origin: tuple, scale: float = 0.8) -> None:
        x, y = origin
        cv2.putText(panel, text, (x + 1, y + 1),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 2)
        cv2.putText(panel, text, (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2)
