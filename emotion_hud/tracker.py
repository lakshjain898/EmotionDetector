"""IOU-based multi-face tracker with per-track temporal state & smoothing.

Each Track carries the fused, smoothed perception state for one person:
landmark-derived geometry, blink dynamics, DeepFace attributes and the
attention/engagement model output, plus rolling history for sparklines.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from .asymmetry import AsymmetryState
from .attention import AttentionState
from .config import EngineConfig, EMOTION_ORDER
from .face_analyzer import FaceAttributes
from .geometry import GazeState, HeadPose
from .landmarks import FaceLandmarks

BBox = Tuple[int, int, int, int]


def _iou(a: BBox, b: BBox) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0 = max(ax, bx)
    y0 = max(ay, by)
    x1 = min(ax + aw, bx + bw)
    y1 = min(ay + ah, by + bh)
    iw, ih = max(0, x1 - x0), max(0, y1 - y0)
    inter = iw * ih
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _ema(old: Optional[float], new: float, w: float) -> float:
    if old is None:
        return new
    return (1 - w) * old + w * new


@dataclass
class Track:
    id: int
    cfg: EngineConfig
    bbox: BBox
    created: float
    last_seen: int = 0
    missing: int = 0
    landmarks: Optional[FaceLandmarks] = None

    # smoothed geometry
    pose: Optional[HeadPose] = None
    yaw: Optional[float] = None
    pitch: Optional[float] = None
    roll: Optional[float] = None
    gaze: Optional[GazeState] = None
    gaze_h: Optional[float] = None
    gaze_v: Optional[float] = None

    # blink dynamics
    ear: float = 0.3
    _below: int = 0
    blink_count: int = 0
    _blink_times: Deque[float] = field(default_factory=lambda: deque(maxlen=40))
    blink_rate: float = 0.0       # blinks per minute

    # smoothed emotion + attributes
    emotions: Dict[str, float] = field(default_factory=dict)
    attrs: Optional[FaceAttributes] = None

    # attention model (smoothed)
    attention: float = 0.0
    engagement: float = 0.0
    focus: float = 0.0
    valence: float = 0.0
    arousal: float = 0.0
    affect_label: str = "neutral"
    state: Optional[AttentionState] = None

    # facial symmetry (smoothed 0..100 scores; sides/label read from .asym)
    sym: float = 100.0
    sym_mouth: float = 100.0
    sym_eyes: float = 100.0
    sym_brows: float = 100.0
    sym_structure: float = 100.0
    asym: Optional[AsymmetryState] = None

    # rolling history (for sparklines / trails)
    hist_attention: Deque[float] = field(default_factory=deque)
    hist_engagement: Deque[float] = field(default_factory=deque)
    hist_va: Deque[Tuple[float, float]] = field(default_factory=deque)
    _pose_window: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=20))

    def __post_init__(self):
        n = self.cfg.history_length
        self.hist_attention = deque(maxlen=n)
        self.hist_engagement = deque(maxlen=n)
        self.hist_va = deque(maxlen=max(40, n // 3))

    # ------------------------------------------------------------------ #
    @property
    def age_seconds(self) -> float:
        return time.time() - self.created

    @property
    def pose_stability(self) -> float:
        if len(self._pose_window) < 4:
            return 0.6
        arr = np.array(self._pose_window)
        var = float(np.mean(np.std(arr, axis=0)))
        # ~0 deg std -> 1.0, ~15 deg std -> ~0
        return float(max(0.0, min(1.0, 1.0 - var / 15.0)))

    def update_bbox(self, bbox: BBox):
        w = 0.5
        ox, oy, ow, oh = self.bbox
        nx, ny, nw, nh = bbox
        self.bbox = (int(_ema(ox, nx, w)), int(_ema(oy, ny, w)),
                     int(_ema(ow, nw, w)), int(_ema(oh, nh, w)))

    def update_pose(self, pose: Optional[HeadPose]):
        if pose is None:
            return
        w = self.cfg.metric_smoothing
        self.pose = pose
        self.yaw = _ema(self.yaw, pose.yaw, w)
        self.pitch = _ema(self.pitch, pose.pitch, w)
        self.roll = _ema(self.roll, pose.roll, w)
        self._pose_window.append((pose.yaw, pose.pitch))

    def update_gaze(self, gaze: Optional[GazeState]):
        if gaze is None:
            return
        w = self.cfg.metric_smoothing
        self.gaze = gaze
        self.gaze_h = _ema(self.gaze_h, gaze.h_offset, w)
        self.gaze_v = _ema(self.gaze_v, gaze.v_offset, w)

    def update_blink(self, ear: float, now: float):
        self.ear = _ema(self.ear, ear, 0.5)
        if ear < self.cfg.ear_blink_threshold:
            self._below += 1
        else:
            if self._below >= self.cfg.ear_consec_frames:
                self.blink_count += 1
                self._blink_times.append(now)
            self._below = 0
        # blinks/min over the trailing 60 s window
        cutoff = now - 60.0
        recent = [t for t in self._blink_times if t >= cutoff]
        span = max(1e-3, now - (recent[0] if recent else now))
        if len(recent) >= 2 and span > 5.0:
            self.blink_rate = len(recent) * 60.0 / span
        elif self.age_seconds > 5.0:
            self.blink_rate = len(recent) * 60.0 / min(60.0, self.age_seconds)

    @property
    def eye_open(self) -> float:
        # Map EAR ~[0.15 closed .. 0.32 wide] to 0..1
        return float(max(0.0, min(1.0, (self.ear - 0.15) / 0.17)))

    def update_emotions(self, emotions: Optional[Dict[str, float]]):
        if not emotions:
            return
        w = self.cfg.emotion_smoothing
        if not self.emotions:
            self.emotions = dict(emotions)
            return
        for k in EMOTION_ORDER:
            self.emotions[k] = _ema(self.emotions.get(k, 0.0),
                                    emotions.get(k, 0.0), w)
        s = sum(self.emotions.values()) or 1.0
        for k in self.emotions:
            self.emotions[k] /= s

    @property
    def dominant_emotion(self) -> str:
        if not self.emotions:
            return ""
        return max(self.emotions, key=self.emotions.get)

    def update_state(self, st: AttentionState):
        w = self.cfg.metric_smoothing
        self.state = st
        self.attention = _ema(self.attention, st.attention, w)
        self.engagement = _ema(self.engagement, st.engagement, w)
        self.focus = _ema(self.focus, st.focus_quality, w)
        self.valence = _ema(self.valence, st.valence, w)
        self.arousal = _ema(self.arousal, st.arousal, w)
        self.affect_label = st.affect_label
        self.hist_attention.append(self.attention)
        self.hist_engagement.append(self.engagement)
        self.hist_va.append((self.valence, self.arousal))

    def update_asymmetry(self, st: Optional[AsymmetryState]):
        if st is None or not st.ok:
            return
        w = self.cfg.metric_smoothing
        self.asym = st
        self.sym = _ema(self.sym, st.symmetry, w)
        self.sym_mouth = _ema(self.sym_mouth, st.mouth, w)
        self.sym_eyes = _ema(self.sym_eyes, st.eyes, w)
        self.sym_brows = _ema(self.sym_brows, st.brows, w)
        self.sym_structure = _ema(self.sym_structure, st.structure, w)


class FaceTracker:
    def __init__(self, cfg: EngineConfig):
        self.cfg = cfg
        self.tracks: Dict[int, Track] = {}
        self._next_id = 1
        self._frame = 0

    def assign(self, detections: List[FaceLandmarks]) -> List[Tuple[Track, FaceLandmarks]]:
        """Match detections to tracks via greedy IOU; create/age as needed."""
        self._frame += 1
        pairs: List[Tuple[Track, FaceLandmarks]] = []
        unmatched = set(range(len(detections)))

        # Build IOU candidate list and greedily match best first.
        candidates = []
        for tid, tr in self.tracks.items():
            for di, det in enumerate(detections):
                iou = _iou(tr.bbox, det.bbox)
                if iou >= self.cfg.track_iou_threshold:
                    candidates.append((iou, tid, di))
        candidates.sort(reverse=True)

        used_tracks = set()
        used_dets = set()
        match: Dict[int, int] = {}   # tid -> di
        for iou, tid, di in candidates:
            if tid in used_tracks or di in used_dets:
                continue
            used_tracks.add(tid)
            used_dets.add(di)
            match[tid] = di

        # update matched tracks
        for tid, di in match.items():
            tr = self.tracks[tid]
            det = detections[di]
            tr.update_bbox(det.bbox)
            tr.landmarks = det
            tr.missing = 0
            tr.last_seen = self._frame
            pairs.append((tr, det))
            unmatched.discard(di)

        # create new tracks for unmatched detections
        for di in sorted(unmatched):
            det = detections[di]
            tr = Track(id=self._next_id, cfg=self.cfg, bbox=det.bbox,
                       created=time.time(), last_seen=self._frame,
                       landmarks=det)
            self.tracks[self._next_id] = tr
            self._next_id += 1
            pairs.append((tr, det))

        # age & cull tracks that were not matched this frame
        dead = []
        for tid, tr in self.tracks.items():
            if tid not in match and tr.last_seen != self._frame:
                tr.missing += 1
                if tr.missing > self.cfg.track_max_missing:
                    dead.append(tid)
        for tid in dead:
            del self.tracks[tid]

        return pairs

    def dead_ids(self, before: Dict[int, Track]) -> List[int]:
        return [tid for tid in before if tid not in self.tracks]
