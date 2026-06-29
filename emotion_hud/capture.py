"""Threaded webcam capture so frame grabbing never stalls the render loop."""
from __future__ import annotations

import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np


class VideoStream:
    def __init__(self, index=0, width=1280, height=720, fps=30, mirror=True):
        self.index = index
        self.mirror = mirror
        self._cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)  # DSHOW = fast on Windows
        if not self._cap.isOpened():
            # Retry with the default backend for non-Windows / other drivers.
            self._cap = cv2.VideoCapture(index)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, fps)

        self._frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._ok = self._cap.isOpened()
        self._thread = threading.Thread(target=self._run, daemon=True)
        if self._ok:
            self._thread.start()

    @property
    def opened(self) -> bool:
        return self._ok

    @property
    def resolution(self) -> Tuple[int, int]:
        return (int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    def _run(self):
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            if self.mirror:
                frame = cv2.flip(frame, 1)
            with self._lock:
                self._frame = frame

    def read(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def release(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._cap.release()
