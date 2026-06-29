"""MediaPipe face-landmark wrapper (Tasks API).

Produces, for each detected face, a dense 478-point array of landmark pixel
coordinates (468 mesh + 10 iris) plus a derived bounding box. Built on the
modern ``mediapipe.tasks`` Face Landmarker — the legacy ``mp.solutions`` API
was removed in recent MediaPipe releases.

The Tasks API needs a ``face_landmarker.task`` model file (the old API bundled
it). It is resolved from a few standard locations and, if missing, downloaded
once from Google's official model host; after that the engine runs offline.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    _MP_OK = True
except Exception:  # pragma: no cover - optional dependency guard
    mp = mp_python = mp_vision = None
    _MP_OK = False


MODEL_FILENAME = "face_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")


def _model_candidates() -> List[str]:
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)            # project root
    paths = []
    env = os.environ.get("EMOTION_HUD_FACE_MODEL")
    if env:
        paths.append(env)
    paths += [
        os.path.join(root, "models", MODEL_FILENAME),
        os.path.join(os.getcwd(), "models", MODEL_FILENAME),
        os.path.join(os.path.expanduser("~"), ".cache", "emotion_hud",
                     MODEL_FILENAME),
    ]
    return paths


def resolve_model(model_path: Optional[str] = None, download: bool = True) -> str:
    """Return a path to face_landmarker.task, downloading it once if needed."""
    if model_path and os.path.isfile(model_path):
        return model_path
    for p in _model_candidates():
        if os.path.isfile(p):
            return p
    if not download:
        raise RuntimeError(
            f"{MODEL_FILENAME} not found. Download it from {MODEL_URL} and put "
            f"it in a 'models/' folder next to main.py.")

    dst = _model_candidates()[1 if not os.environ.get("EMOTION_HUD_FACE_MODEL")
                              else 0]
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    print(f"[setup] downloading face landmark model -> {dst}")
    try:
        import urllib.request
        with urllib.request.urlopen(MODEL_URL, timeout=60) as r, open(dst, "wb") as f:
            f.write(r.read())
    except Exception as exc:
        raise RuntimeError(
            f"Could not download {MODEL_FILENAME} ({exc}). Download it manually "
            f"from {MODEL_URL} into a 'models/' folder next to main.py.")
    print(f"[setup] model ready ({os.path.getsize(dst) // 1024} KB).")
    return dst


# --- Landmark index reference (MediaPipe Face Mesh, 468 + 10 iris) --------- #
# Eyes (for Eye Aspect Ratio). Order: outer, top1, top2, inner, bot2, bot1
LEFT_EYE_EAR = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_EAR = [362, 385, 387, 263, 373, 380]

# Eye corners & lids for gaze framing
LEFT_EYE_CORNERS = (33, 133)     # outer, inner
RIGHT_EYE_CORNERS = (362, 263)
LEFT_EYE_LIDS = (159, 145)       # top, bottom
RIGHT_EYE_LIDS = (386, 374)

# Iris centers (present only when refine_landmarks=True)
LEFT_IRIS = 468
RIGHT_IRIS = 473
LEFT_IRIS_RING = [469, 470, 471, 472]
RIGHT_IRIS_RING = [474, 475, 476, 477]

# Points used for solvePnP head-pose estimation
POSE_LANDMARKS = {
    "nose_tip": 1,
    "chin": 152,
    "left_eye_corner": 33,
    "right_eye_corner": 263,
    "left_mouth": 61,
    "right_mouth": 291,
}

# Canonical 3D model (mm-ish, arbitrary scale) matching POSE_LANDMARKS order.
# Image-aligned convention: +X right, +Y DOWN, +Z into the scene — so a face
# pointed straight at the camera solves to ~identity rotation (yaw=pitch=roll≈0).
MODEL_POINTS_3D = np.array([
    (0.0, 0.0, 0.0),          # nose tip
    (0.0, 63.6, -12.5),       # chin   (below nose -> +Y)
    (-43.3, -32.7, -26.0),    # left eye outer corner  (above nose -> -Y)
    (43.3, -32.7, -26.0),     # right eye outer corner
    (-28.9, 28.9, -24.1),     # left mouth corner
    (28.9, 28.9, -24.1),      # right mouth corner
], dtype=np.float64)


@dataclass
class FaceLandmarks:
    points: np.ndarray          # (N, 2) float32 pixel coords
    points_norm: np.ndarray     # (N, 3) normalized coords incl. z
    bbox: Tuple[int, int, int, int]   # x, y, w, h (clipped to frame)
    has_iris: bool

    def pt(self, idx: int) -> np.ndarray:
        return self.points[idx]


class FaceMeshDetector:
    """Wrapper around the MediaPipe Tasks Face Landmarker (VIDEO mode)."""

    def __init__(self, max_faces=4, min_det=0.5, min_track=0.5,
                 model_path: Optional[str] = None):
        if not _MP_OK:
            raise RuntimeError(
                "mediapipe is not installed. Run: pip install mediapipe")
        model = resolve_model(model_path)
        options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=max_faces,
            min_face_detection_confidence=min_det,
            min_face_presence_confidence=min_det,
            min_tracking_confidence=min_track,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        self._last_ts = -1

    def process(self, frame_bgr: np.ndarray) -> List[FaceLandmarks]:
        h, w = frame_bgr.shape[:2]
        # cvtColor yields a C-contiguous uint8 array (required by mp.Image).
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        ts = int(time.perf_counter() * 1000)
        if ts <= self._last_ts:          # timestamps must strictly increase
            ts = self._last_ts + 1
        self._last_ts = ts

        result = self._landmarker.detect_for_video(mp_image, ts)
        faces: List[FaceLandmarks] = []
        if not result.face_landmarks:
            return faces

        for fl in result.face_landmarks:          # list per face
            n = len(fl)
            norm = np.empty((n, 3), dtype=np.float32)
            for i, lm in enumerate(fl):
                norm[i] = (lm.x, lm.y, lm.z)
            pts = np.column_stack([norm[:, 0] * w, norm[:, 1] * h]).astype(np.float32)

            xs, ys = pts[:, 0], pts[:, 1]
            x0 = int(max(0, np.min(xs)))
            y0 = int(max(0, np.min(ys)))
            x1 = int(min(w, np.max(xs)))
            y1 = int(min(h, np.max(ys)))
            bbox = (x0, y0, max(1, x1 - x0), max(1, y1 - y0))
            faces.append(FaceLandmarks(
                points=pts,
                points_norm=norm,
                bbox=bbox,
                has_iris=n >= 478,
            ))
        return faces

    def close(self):
        try:
            self._landmarker.close()
        except Exception:
            pass
