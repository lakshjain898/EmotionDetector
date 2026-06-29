"""Central configuration, color palette and tunable constants.

Colors are stored in OpenCV BGR order.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

BGR = Tuple[int, int, int]


# --------------------------------------------------------------------------- #
#  Runtime configuration
# --------------------------------------------------------------------------- #
@dataclass
class EngineConfig:
    """All runtime knobs in one place. Overridable from the CLI."""

    # --- capture ---------------------------------------------------------- #
    camera_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720
    target_fps: int = 30
    mirror: bool = True  # selfie view feels natural

    # --- detection / landmarks ------------------------------------------- #
    max_faces: int = 4
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5

    # --- emotion / age / gender analysis (ONNX Runtime) ------------------ #
    enable_emotion: bool = True
    # How aggressively the worker re-analyses each face (seconds).
    analysis_min_interval: float = 0.35

    # --- smoothing -------------------------------------------------------- #
    emotion_smoothing: float = 0.55   # EMA weight for new emotion vectors
    metric_smoothing: float = 0.30    # EMA weight for attention/pose metrics

    # --- tracking --------------------------------------------------------- #
    track_iou_threshold: float = 0.30
    track_max_missing: int = 15       # frames a track survives without a match

    # --- blink / gaze ----------------------------------------------------- #
    ear_blink_threshold: float = 0.21
    ear_consec_frames: int = 2

    # --- hud -------------------------------------------------------------- #
    show_mesh: bool = False           # toggle dense landmark mesh (key 'm')
    show_help: bool = True
    history_length: int = 160         # samples kept for sparklines

    # --- output ----------------------------------------------------------- #
    snapshot_dir: str = "captures"
    recording_dir: str = "recordings"


# --------------------------------------------------------------------------- #
#  Palette
# --------------------------------------------------------------------------- #
class Palette:
    BG          = (18, 18, 22)
    PANEL       = (28, 28, 36)
    PANEL_LIGHT = (44, 44, 56)
    OUTLINE     = (70, 70, 86)
    TEXT        = (235, 235, 240)
    TEXT_DIM    = (150, 150, 165)
    ACCENT      = (255, 196, 0)     # amber
    ACCENT_2    = (255, 110, 60)    # orange
    GOOD        = (90, 220, 120)    # green
    WARN        = (40, 180, 250)    # gold/orange
    BAD         = (70, 70, 235)     # red
    CYAN        = (230, 200, 60)
    MAGENTA     = (200, 80, 220)
    GRID        = (55, 55, 68)


# Emotion -> display color (BGR)
EMOTION_COLORS: Dict[str, BGR] = {
    "angry":    (60, 60, 230),
    "disgust":  (90, 170, 80),
    "fear":     (170, 80, 140),
    "happy":    (60, 210, 250),
    "sad":      (210, 150, 80),
    "surprise": (250, 210, 70),
    "neutral":  (185, 185, 195),
}

EMOTION_ORDER = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
EMOTION_GLYPH = {
    "angry": "ANGRY", "disgust": "DISGUST", "fear": "FEAR", "happy": "HAPPY",
    "sad": "SAD", "surprise": "SURPRISE", "neutral": "NEUTRAL",
}

# Emotion -> (valence, arousal) anchor in the affective circumplex, range [-1, 1]
EMOTION_VA: Dict[str, Tuple[float, float]] = {
    "happy":    (0.90, 0.45),
    "surprise": (0.35, 0.90),
    "neutral":  (0.00, 0.00),
    "sad":      (-0.80, -0.45),
    "angry":    (-0.70, 0.80),
    "fear":     (-0.65, 0.75),
    "disgust":  (-0.60, 0.35),
}


def emotion_color(name: str) -> BGR:
    return EMOTION_COLORS.get((name or "").lower(), Palette.TEXT_DIM)
