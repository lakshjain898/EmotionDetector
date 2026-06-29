"""Per-face geometric analytics derived purely from landmarks:

* 3D head pose (yaw / pitch / roll) via solvePnP
* Eye Aspect Ratio (blink detection signal)
* Iris-based gaze direction (horizontal / vertical offset, [-1, 1])
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from . import landmarks as L


@dataclass
class HeadPose:
    yaw: float          # +right / -left  (degrees)
    pitch: float        # +down  / -up    (degrees)
    roll: float         # +cw    / -ccw   (degrees)
    rvec: np.ndarray
    tvec: np.ndarray
    cam_matrix: np.ndarray
    ok: bool = True


@dataclass
class GazeState:
    h_offset: float     # -1 (look left) .. +1 (look right), 0 = center
    v_offset: float     # -1 (look up)   .. +1 (look down),  0 = center
    on_screen: bool
    left_iris: Optional[Tuple[int, int]] = None
    right_iris: Optional[Tuple[int, int]] = None


# --------------------------------------------------------------------------- #
#  Head pose
# --------------------------------------------------------------------------- #
def estimate_head_pose(face: L.FaceLandmarks, frame_w: int,
                       frame_h: int) -> Optional[HeadPose]:
    """Robust head pose.

    Numeric yaw/pitch/roll are derived geometrically from landmarks in the
    image plane (deterministic, frontal ≈ 0°, no solvePnP 180° ambiguity).
    solvePnP is still used — only for the projected 3D axis gizmo — and is
    purely cosmetic, so any failure there degrades gracefully.
    """
    try:
        le = face.pt(L.POSE_LANDMARKS["left_eye_corner"]).astype(np.float64)
        re = face.pt(L.POSE_LANDMARKS["right_eye_corner"]).astype(np.float64)
        nose = face.pt(L.POSE_LANDMARKS["nose_tip"]).astype(np.float64)
        chin = face.pt(L.POSE_LANDMARKS["chin"]).astype(np.float64)
    except Exception:
        return None

    eye_mid = (le + re) / 2.0
    eye_vec = re - le
    eye_dist = float(max(1.0, np.linalg.norm(eye_vec)))

    # roll: tilt of the inter-ocular line (0 when eyes are level)
    roll = float(np.degrees(np.arctan2(eye_vec[1], eye_vec[0])))

    # face-local axes in the image plane
    ux = eye_vec / eye_dist            # "right" along the eye line
    uy = np.array([-ux[1], ux[0]])     # "down" the face (toward the chin)

    # yaw: horizontal offset of the nose from the eye midpoint (eye-widths).
    nx = float(np.dot(nose - eye_mid, ux)) / eye_dist
    yaw = float(np.clip(nx / 0.40, -1.6, 1.6) * 45.0)

    # pitch: where the nose sits vertically between eye line and chin.
    face_v = float(np.dot(chin - eye_mid, uy)) / eye_dist
    nose_v = float(np.dot(nose - eye_mid, uy)) / eye_dist
    rn = nose_v / max(1e-3, face_v)
    pitch = float(np.clip((rn - 0.36) / 0.14, -1.6, 1.6) * 30.0)

    # --- solvePnP (gizmo only) ------------------------------------------- #
    rvec = tvec = None
    focal = float(frame_w)
    cam = np.array([[focal, 0, frame_w / 2.0],
                    [0, focal, frame_h / 2.0],
                    [0, 0, 1]], dtype=np.float64)
    try:
        image_pts = np.array(
            [face.pt(L.POSE_LANDMARKS[k]) for k in
             ("nose_tip", "chin", "left_eye_corner", "right_eye_corner",
              "left_mouth", "right_mouth")], dtype=np.float64)
        ok, rvec, tvec = cv2.solvePnP(
            L.MODEL_POINTS_3D, image_pts, cam, np.zeros((4, 1)),
            flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            rvec = tvec = None
    except Exception:
        rvec = tvec = None

    return HeadPose(yaw=yaw, pitch=pitch, roll=_wrap_deg(roll),
                    rvec=rvec, tvec=tvec, cam_matrix=cam, ok=True)


def _wrap_deg(a: float) -> float:
    a = (a + 180.0) % 360.0 - 180.0
    return a


def pose_axis_endpoints(pose: HeadPose, origin: Tuple[float, float],
                        length: float = 80.0):
    """Project a 3D axis from the nose for the orientation gizmo."""
    axis = np.float64([[length, 0, 0], [0, length, 0], [0, 0, length]])
    dist = np.zeros((4, 1))
    pts, _ = cv2.projectPoints(axis, pose.rvec, pose.tvec, pose.cam_matrix, dist)
    pts = pts.reshape(-1, 2)
    o = np.array(origin, dtype=np.float64)
    return o, pts  # origin, [x_end, y_end, z_end]


# --------------------------------------------------------------------------- #
#  Eye Aspect Ratio (blink signal)
# --------------------------------------------------------------------------- #
def _ear(face: L.FaceLandmarks, idx) -> float:
    p = [face.pt(i) for i in idx]
    a = np.linalg.norm(p[1] - p[5])
    b = np.linalg.norm(p[2] - p[4])
    c = np.linalg.norm(p[0] - p[3])
    if c < 1e-6:
        return 0.0
    return float((a + b) / (2.0 * c))


def eye_aspect_ratio(face: L.FaceLandmarks) -> Tuple[float, float, float]:
    left = _ear(face, L.LEFT_EYE_EAR)
    right = _ear(face, L.RIGHT_EYE_EAR)
    return left, right, (left + right) / 2.0


# --------------------------------------------------------------------------- #
#  Gaze
# --------------------------------------------------------------------------- #
def _iris_offset(face, corners, lids, iris_idx) -> Tuple[float, float, Tuple[int, int]]:
    outer = face.pt(corners[0])
    inner = face.pt(corners[1])
    top = face.pt(lids[0])
    bot = face.pt(lids[1])
    iris = face.pt(iris_idx)

    eye_cx = (outer[0] + inner[0]) / 2.0
    eye_cy = (top[1] + bot[1]) / 2.0
    half_w = max(1.0, abs(inner[0] - outer[0]) / 2.0)
    half_h = max(1.0, abs(bot[1] - top[1]) / 2.0)

    h = (iris[0] - eye_cx) / half_w
    v = (iris[1] - eye_cy) / half_h
    return float(h), float(v), (int(iris[0]), int(iris[1]))


def estimate_gaze(face: L.FaceLandmarks) -> Optional[GazeState]:
    if not face.has_iris:
        return None
    lh, lv, lc = _iris_offset(face, L.LEFT_EYE_CORNERS, L.LEFT_EYE_LIDS, L.LEFT_IRIS)
    rh, rv, rc = _iris_offset(face, L.RIGHT_EYE_CORNERS, L.RIGHT_EYE_LIDS, L.RIGHT_IRIS)
    h = (lh + rh) / 2.0
    v = (lv + rv) / 2.0
    # Mirror so +h means subject looking to their right == frame right.
    h = float(np.clip(h, -1.5, 1.5))
    v = float(np.clip(v, -1.5, 1.5))
    on_screen = abs(h) < 0.45 and abs(v) < 0.55
    return GazeState(h_offset=h, v_offset=v, on_screen=on_screen,
                     left_iris=lc, right_iris=rc)
