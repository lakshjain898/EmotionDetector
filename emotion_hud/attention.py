"""Fused attention + engagement model and affective-state projection.

These are heuristic, explainable models (no extra training required) that
combine head pose, gaze, blink dynamics and emotion into interpretable
0..1 scores plus a valence/arousal point.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

from .config import EMOTION_VA
from .geometry import GazeState, HeadPose


def _bell(x: float, sigma: float) -> float:
    """Gaussian falloff in [0, 1], peak 1 at x = 0."""
    return math.exp(-(x * x) / (2.0 * sigma * sigma))


@dataclass
class AttentionState:
    attention: float = 0.0        # 0..1 — is the subject looking / oriented at screen
    engagement: float = 0.0       # 0..1 — affect + alertness + steadiness
    focus_quality: float = 0.0    # 0..1 — steadiness of gaze/pose over time
    valence: float = 0.0          # -1..1
    arousal: float = 0.0          # -1..1
    affect_label: str = "neutral"
    components: Dict[str, float] = field(default_factory=dict)


def compute_attention(pose: Optional[HeadPose], gaze: Optional[GazeState],
                      blink_rate: float, eye_open: float,
                      pose_stability: float, emotions: Optional[Dict[str, float]]
                      ) -> AttentionState:
    # --- orientation: how frontal is the head? ---------------------------- #
    if pose is not None:
        yaw_term = _bell(pose.yaw, 22.0)
        pitch_term = _bell(pose.pitch, 20.0)
        roll_term = _bell(pose.roll, 28.0)
        head_score = 0.5 * yaw_term + 0.35 * pitch_term + 0.15 * roll_term
    else:
        head_score = 0.5

    # --- gaze: are the eyes pointed at the screen? ------------------------ #
    if gaze is not None:
        gaze_h = _bell(gaze.h_offset, 0.32)
        gaze_v = _bell(gaze.v_offset, 0.40)
        gaze_score = 0.6 * gaze_h + 0.4 * gaze_v
    else:
        gaze_score = head_score  # fall back to head orientation

    # --- alertness: eyes open & blink rate in a healthy band -------------- #
    # Typical relaxed blink rate ~ 12-20/min. Very low => stare/fatigue,
    # very high => drowsiness/stress.
    if blink_rate <= 0:
        blink_term = 0.7
    else:
        blink_term = _bell(blink_rate - 16.0, 14.0)
    alert = 0.65 * eye_open + 0.35 * blink_term

    attention = 0.5 * gaze_score + 0.32 * head_score + 0.18 * alert
    attention = max(0.0, min(1.0, attention))

    # --- affect from emotion vector --------------------------------------- #
    valence, arousal, affect_label = _affect(emotions)
    # Engaged affect = elevated arousal with non-negative valence, or strong
    # emotional intensity in general.
    intensity = min(1.0, abs(valence) * 0.6 + abs(arousal) * 0.8)
    positive = (valence + 1.0) / 2.0
    affect_engage = 0.55 * intensity + 0.45 * positive

    engagement = (0.45 * attention + 0.30 * affect_engage +
                  0.15 * pose_stability + 0.10 * alert)
    engagement = max(0.0, min(1.0, engagement))

    return AttentionState(
        attention=attention,
        engagement=engagement,
        focus_quality=max(0.0, min(1.0, pose_stability)),
        valence=valence,
        arousal=arousal,
        affect_label=affect_label,
        components={
            "head": head_score,
            "gaze": gaze_score,
            "alert": alert,
            "affect": affect_engage,
            "stability": pose_stability,
        },
    )


def _affect(emotions: Optional[Dict[str, float]]) -> Tuple[float, float, str]:
    if not emotions:
        return 0.0, 0.0, "neutral"
    total = sum(emotions.values()) or 1.0
    v = a = 0.0
    for name, prob in emotions.items():
        ev, ea = EMOTION_VA.get(name.lower(), (0.0, 0.0))
        w = prob / total
        v += ev * w
        a += ea * w
    v = max(-1.0, min(1.0, v))
    a = max(-1.0, min(1.0, a))
    return v, a, _quadrant(v, a)


def _quadrant(v: float, a: float) -> str:
    if abs(v) < 0.12 and abs(a) < 0.12:
        return "neutral"
    if v >= 0 and a >= 0:
        return "excited / elated"
    if v >= 0 and a < 0:
        return "calm / content"
    if v < 0 and a >= 0:
        return "tense / agitated"
    return "subdued / down"
