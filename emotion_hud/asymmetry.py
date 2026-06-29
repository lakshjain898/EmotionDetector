"""Facial asymmetry analysis.

Measures how far the face departs from bilateral (left/right) symmetry, using a
*mirror-residual* method in a face-local, roll-corrected coordinate frame:

  1. Build a 2D face frame from the outer eye corners (lateral axis) and its
     perpendicular (vertical axis); normalise by inter-ocular distance so the
     scores are scale-invariant.
  2. Estimate the facial midline from central (on-axis) landmarks.
  3. For each known symmetric landmark pair, reflect the left member across the
     midline and measure its residual distance to the right member. Zero
     residual == perfect symmetry.

Scores are reported as 0..100 *symmetry* values per region (mouth, eyes, brows,
bone/soft-tissue structure) plus an overall index, the side that dominates each
expressive asymmetry, and a confidence that falls off as the head turns away
from the camera (2D asymmetry is yaw-contaminated, so we say so honestly).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import landmarks as L
from .geometry import HeadPose, eye_aspect_ratio


# --- symmetric landmark pairs (left_index, right_index) -------------------- #
# Stable bone / soft-tissue structure (expression-independent).
STRUCT_PAIRS: List[Tuple[int, int]] = [
    (33, 263), (133, 362), (130, 359), (243, 463),     # eye corners
    (98, 327), (129, 358), (49, 279), (64, 294),       # nose wings
    (50, 280), (116, 345), (117, 346), (118, 347),     # cheeks
    (234, 454), (127, 356), (93, 323), (132, 361),     # temples / oval
    (58, 288), (172, 397), (136, 365), (150, 379),     # jawline
    (149, 378), (176, 400), (148, 377),                # lower jaw / chin sides
]
MOUTH_PAIRS = [(61, 291), (40, 270), (37, 267), (84, 314), (91, 321), (146, 375)]
BROW_PAIRS = [(105, 334), (107, 336), (46, 276), (65, 295), (52, 282), (70, 300)]

# Central, on-midline landmarks used to estimate the symmetry axis.
CENTRAL = [10, 168, 6, 197, 195, 5, 4, 1, 0, 13, 14, 17, 18, 200, 199, 175, 152]

# Defining landmarks for dominant-side readouts.
MOUTH_CORNERS = (61, 291)
BROW_CENTERS = (105, 334)


@dataclass
class AsymmetryState:
    symmetry: float = 100.0        # overall 0..100 (100 = perfectly symmetric)
    mouth: float = 100.0
    eyes: float = 100.0
    brows: float = 100.0
    structure: float = 100.0
    mouth_side: str = "—"          # image side that is raised / pulled
    brow_side: str = "—"
    eye_side: str = "—"            # image side that is more closed
    confidence: float = 0.0        # 0..1, low when head is turned
    label: str = "balanced"
    ok: bool = False

    @property
    def asymmetry(self) -> float:
        return max(0.0, 100.0 - self.symmetry)


# --------------------------------------------------------------------------- #
def _face_frame(face: L.FaceLandmarks):
    le = face.pt(33).astype(np.float64)
    re = face.pt(263).astype(np.float64)
    eye_mid = (le + re) / 2.0
    ux = re - le
    d = float(np.linalg.norm(ux))
    if d < 1e-6:
        return None
    ux = ux / d
    uy = np.array([-ux[1], ux[0]])     # points "down" the face
    return eye_mid, ux, uy, d


def _proj(p, eye_mid, ux, uy, d):
    q = p.astype(np.float64) - eye_mid
    return float(np.dot(q, ux)) / d, float(np.dot(q, uy)) / d


def _pair_residual(face, pairs, eye_mid, ux, uy, d, m) -> float:
    """Mean reflected residual (in inter-ocular units) over a set of pairs."""
    res = []
    for li, ri in pairs:
        lx, ly = _proj(face.pt(li), eye_mid, ux, uy, d)
        rx, ry = _proj(face.pt(ri), eye_mid, ux, uy, d)
        lx_ref = 2.0 * m - lx          # reflect left member across the midline
        res.append(math.hypot(lx_ref - rx, ly - ry))
    return float(np.mean(res)) if res else 0.0


def _score(asym: float, divisor: float) -> float:
    return 100.0 * (1.0 - min(1.0, max(0.0, asym) / divisor))


def _side(face, idx, midline_x: float) -> str:
    return "LEFT" if float(face.pt(idx)[0]) < midline_x else "RIGHT"


def compute_asymmetry(face: L.FaceLandmarks,
                      pose: Optional[HeadPose] = None) -> Optional[AsymmetryState]:
    fr = _face_frame(face)
    if fr is None:
        return None
    eye_mid, ux, uy, d = fr
    midline_x = float(eye_mid[0])

    # midline lateral offset (≈0 for a symmetric, frontal face)
    m = float(np.mean([_proj(face.pt(c), eye_mid, ux, uy, d)[0] for c in CENTRAL]))

    # --- regional mirror residuals --------------------------------------- #
    struct_res = _pair_residual(face, STRUCT_PAIRS, eye_mid, ux, uy, d, m)
    mouth_res = _pair_residual(face, MOUTH_PAIRS, eye_mid, ux, uy, d, m)
    brow_res = _pair_residual(face, BROW_PAIRS, eye_mid, ux, uy, d, m)

    structure = _score(struct_res, 0.10)
    mouth = _score(mouth_res, 0.14)
    brows = _score(brow_res, 0.09)

    # --- eye openness asymmetry (EAR) ------------------------------------ #
    earl, earr, earm = eye_aspect_ratio(face)
    eye_asym = abs(earl - earr) / max(0.05, earm)
    eyes = _score(eye_asym, 0.60)

    # --- dominant sides --------------------------------------------------- #
    cl, cr = MOUTH_CORNERS
    # higher corner == smaller image-y == the "raised" side
    mouth_side = (_side(face, cl, midline_x) if face.pt(cl)[1] < face.pt(cr)[1]
                  else _side(face, cr, midline_x)) if mouth < 99 else "—"
    bl, br = BROW_CENTERS
    brow_side = (_side(face, bl, midline_x) if face.pt(bl)[1] < face.pt(br)[1]
                 else _side(face, br, midline_x)) if brows < 99 else "—"
    # eye side: which physical eye is more closed (smaller EAR)
    left_eye_x = float(np.mean([face.pt(i)[0] for i in L.LEFT_EYE_EAR]))
    eye_side = "—"
    if eyes < 99:
        closed_x = left_eye_x if earl < earr else \
            float(np.mean([face.pt(i)[0] for i in L.RIGHT_EYE_EAR]))
        eye_side = "LEFT" if closed_x < midline_x else "RIGHT"

    overall = 0.40 * structure + 0.22 * mouth + 0.20 * eyes + 0.18 * brows

    # --- confidence (head turned => unreliable) -------------------------- #
    if pose is not None:
        conf = math.exp(-(pose.yaw / 22.0) ** 2) * math.exp(-(pose.pitch / 34.0) ** 2)
    else:
        conf = 0.65
    conf = float(max(0.0, min(1.0, conf)))

    return AsymmetryState(
        symmetry=float(overall), mouth=float(mouth), eyes=float(eyes),
        brows=float(brows), structure=float(structure),
        mouth_side=mouth_side, brow_side=brow_side, eye_side=eye_side,
        confidence=conf, label=_label(overall), ok=True)


def _label(symmetry: float) -> str:
    if symmetry >= 92:
        return "near-perfect symmetry"
    if symmetry >= 82:
        return "balanced"
    if symmetry >= 70:
        return "mild asymmetry"
    return "pronounced asymmetry"
