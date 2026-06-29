"""The real-time engine: wires capture -> landmarks -> geometry -> attention
-> tracking -> DeepFace -> HUD into one loop, and handles I/O (keys,
snapshots, recording).
"""
from __future__ import annotations

import os
import time
from typing import List, Optional

import cv2
import numpy as np

from . import utils as U
from .asymmetry import compute_asymmetry
from .attention import compute_attention
from .capture import VideoStream
from .config import EngineConfig
from .face_analyzer import FaceAnalyzer
from .geometry import (estimate_gaze, estimate_head_pose, eye_aspect_ratio)
from .hud import HUD
from .landmarks import FaceMeshDetector
from .tracker import FaceTracker

WINDOW = "Neural Emotion & Attention Engine"


def _crop_face(frame: np.ndarray, bbox, pad=0.18) -> np.ndarray:
    x, y, w, h = bbox
    px, py = int(w * pad), int(h * pad)
    x0, y0 = max(0, x - px), max(0, y - py)
    x1 = min(frame.shape[1], x + w + px)
    y1 = min(frame.shape[0], y + h + py)
    if x1 <= x0 or y1 <= y0:
        return np.empty((0, 0, 3), dtype=np.uint8)
    return frame[y0:y1, x0:x1].copy()


class Engine:
    def __init__(self, cfg: EngineConfig):
        self.cfg = cfg
        self.stream = VideoStream(cfg.camera_index, cfg.frame_width,
                                  cfg.frame_height, cfg.target_fps, cfg.mirror)
        self.mesh = FaceMeshDetector(cfg.max_faces, cfg.min_detection_confidence,
                                     cfg.min_tracking_confidence)
        self.analyzer = FaceAnalyzer(enabled=cfg.enable_emotion,
                                     min_interval=cfg.analysis_min_interval)
        self.tracker = FaceTracker(cfg)
        self.hud = HUD(cfg)
        self.fps = U.FPSMeter(0.9)

        self.show_mesh = cfg.show_mesh
        self.show_help = cfg.show_help
        self.paused = False
        self.selected_id: Optional[int] = None
        self._last_frame: Optional[np.ndarray] = None
        self._last_display: Optional[np.ndarray] = None

        self.recording = False
        self._writer: Optional[cv2.VideoWriter] = None

    # ------------------------------------------------------------------ #
    def run(self):
        if not self.stream.opened:
            print(f"[ERROR] Could not open camera index {self.cfg.camera_index}.")
            print("        Try a different --camera index, or close other apps "
                  "using the webcam.")
            return

        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, self.cfg.frame_width, self.cfg.frame_height)
        print("[OK] Engine running. Focus the window and press 'q' to quit.")
        print("     Emotion AI loads on first use (model download may take a "
              "moment the very first time).")

        try:
            while True:
                if not self.paused:
                    frame = self.stream.read()
                    if frame is not None:
                        self._last_frame = frame
                if self._last_frame is None:
                    if cv2.waitKey(10) & 0xFF in (ord('q'), 27):
                        break
                    continue

                display = self._process(self._last_frame.copy())
                self._last_display = display
                cv2.imshow(WINDOW, display)
                self._record_frame(display)

                if not self._handle_keys(cv2.waitKey(1) & 0xFF):
                    break

                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            self.shutdown()

    # ------------------------------------------------------------------ #
    def _process(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        clean = frame.copy()
        now = time.time()

        if not self.paused:
            faces = self.mesh.process(clean)
            pairs = self.tracker.assign(faces)
            live_ids = set(self.tracker.tracks.keys())
            for tr, det in pairs:
                tr.update_pose(estimate_head_pose(det, w, h))
                tr.update_gaze(estimate_gaze(det))
                _, _, ear = eye_aspect_ratio(det)
                tr.update_blink(ear, now)

                self.analyzer.submit(tr.id, _crop_face(clean, det.bbox))
                attrs = self.analyzer.get(tr.id)
                if attrs is not None:
                    tr.attrs = attrs
                    tr.update_emotions(attrs.emotions)

                st = compute_attention(
                    tr.pose, tr.gaze, tr.blink_rate, tr.eye_open,
                    tr.pose_stability, tr.emotions or None)
                tr.update_state(st)

                tr.update_asymmetry(compute_asymmetry(det, tr.pose))

            # release analyzer slots for vanished tracks
            for tid in list(self.analyzer._results.keys()):  # noqa: SLF001
                if tid not in live_ids:
                    self.analyzer.forget(tid)

        fps = self.fps.tick(now)
        info = {
            "fps": fps,
            "analyzer_status": self.analyzer.status,
            "selected_id": self.selected_id,
            "show_mesh": self.show_mesh,
            "show_help": self.show_help,
            "recording": self.recording,
            "paused": self.paused,
        }
        tracks = sorted(self.tracker.tracks.values(), key=lambda t: t.id)
        return self.hud.render(frame, tracks, info)

    # ------------------------------------------------------------------ #
    def _handle_keys(self, key: int) -> bool:
        if key in (ord('q'), 27):
            return False
        if key == ord('m'):
            self.show_mesh = not self.show_mesh
        elif key == ord('h'):
            self.show_help = not self.show_help
        elif key == ord(' '):
            self.paused = not self.paused
        elif key == ord('s'):
            self._snapshot()
        elif key == ord('r'):
            self._toggle_recording()
        elif key == 9:  # TAB
            self._cycle_subject()
        return True

    def _cycle_subject(self):
        ids = sorted(self.tracker.tracks.keys())
        if not ids:
            self.selected_id = None
            return
        if self.selected_id not in ids:
            self.selected_id = ids[0]
        else:
            i = ids.index(self.selected_id)
            self.selected_id = ids[(i + 1) % len(ids)]

    def _snapshot(self):
        if self._last_display is None:
            return
        os.makedirs(self.cfg.snapshot_dir, exist_ok=True)
        path = os.path.join(self.cfg.snapshot_dir,
                            time.strftime("snap_%Y%m%d_%H%M%S.png"))
        cv2.imwrite(path, self._last_display)
        print(f"[SNAP] saved {path}")

    def _toggle_recording(self):
        if self.recording:
            self.recording = False
            if self._writer is not None:
                self._writer.release()
                self._writer = None
                print("[REC] stopped")
            return
        os.makedirs(self.cfg.recording_dir, exist_ok=True)
        path = os.path.join(self.cfg.recording_dir,
                            time.strftime("rec_%Y%m%d_%H%M%S.mp4"))
        h, w = self._last_frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self._writer = cv2.VideoWriter(path, fourcc, 24.0, (w, h))
        if not self._writer.isOpened():
            print("[REC] failed to open writer")
            self._writer = None
            return
        self.recording = True
        print(f"[REC] recording -> {path}")

    def _record_frame(self, frame):
        if self.recording and self._writer is not None:
            self._writer.write(frame)

    # ------------------------------------------------------------------ #
    def shutdown(self):
        if self._writer is not None:
            self._writer.release()
        self.analyzer.close()
        self.mesh.close()
        self.stream.release()
        cv2.destroyAllWindows()
        print("[OK] Shutdown complete.")
