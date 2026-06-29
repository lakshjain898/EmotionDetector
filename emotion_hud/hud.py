"""Cinematic heads-up-display renderer.

Draws, per frame:
  * Top status strip (title, FPS, faces, analyzer status, REC, clock)
  * Per-face augmented overlay (animated brackets, pose gizmo, gaze vector,
    iris markers, identity chip, mini emotion strip)
  * A right-hand focus dossier for the selected face (emotion bars, attention
    + engagement ring gauges, head-pose, gaze, blink dynamics, and a
    valence/arousal affect circumplex with a fading trail)
  * Bottom control hints
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from . import utils as U
from .asymmetry import MOUTH_CORNERS
from .config import (EMOTION_ORDER, EMOTION_COLORS, Palette, emotion_color)
from .geometry import pose_axis_endpoints
from .landmarks import (LEFT_IRIS, RIGHT_IRIS, LEFT_IRIS_RING, RIGHT_IRIS_RING)
from .tracker import Track

BGR = Tuple[int, int, int]
TITLE = "NEURAL EMOTION & ATTENTION ENGINE"


class HUD:
    def __init__(self, cfg):
        self.cfg = cfg
        self.panel_w = 372

    # ================================================================== #
    #  Top-level entry
    # ================================================================== #
    def render(self, frame: np.ndarray, tracks: List[Track], info: dict) -> np.ndarray:
        h, w = frame.shape[:2]
        U.vignette(frame, 0.28)

        selected = self._select_focus(tracks, info.get("selected_id"))
        for tr in tracks:
            self._draw_face(frame, tr, focused=(tr is selected),
                            show_mesh=info.get("show_mesh", False))

        self._top_bar(frame, tracks, info)
        if selected is not None:
            self._focus_panel(frame, selected, info)
            self._affect_panel(frame, selected)
            self._symmetry_panel(frame, selected)
        if info.get("show_help", True):
            self._bottom_bar(frame, info)
        if info.get("recording", False):
            self._rec_flash(frame, info)
        return frame

    # ================================================================== #
    #  Focus selection
    # ================================================================== #
    @staticmethod
    def _select_focus(tracks: List[Track], selected_id) -> Optional[Track]:
        if not tracks:
            return None
        if selected_id is not None:
            for tr in tracks:
                if tr.id == selected_id:
                    return tr
        # default: the largest (closest) face
        return max(tracks, key=lambda t: t.bbox[2] * t.bbox[3])

    # ================================================================== #
    #  Per-face overlay
    # ================================================================== #
    def _draw_face(self, frame, tr: Track, focused: bool, show_mesh: bool):
        x, y, bw, bh = tr.bbox
        col = emotion_color(tr.dominant_emotion) if tr.emotions else Palette.ACCENT
        pulse = 0.5 + 0.5 * math.sin(time.time() * 4.0)

        if show_mesh and tr.landmarks is not None:
            self._draw_mesh(frame, tr, col)

        self._corner_brackets(frame, x, y, bw, bh, col,
                              length=int(0.22 * min(bw, bh)),
                              thickness=2 + (1 if focused else 0))
        if focused:
            cv2.rectangle(frame, (x, y), (x + bw, y + bh),
                          U.lerp_color(col, Palette.TEXT, 0.3 * pulse), 1, cv2.LINE_AA)
            self._symmetry_overlay(frame, tr)

        # identity chip above the box
        emo = tr.dominant_emotion.upper() if tr.dominant_emotion else "ANALYZING…"
        chip = f"#{tr.id}  {emo}"
        cy = max(22, y)
        U.label_chip(frame, chip, (x, cy - 6), fg=Palette.BG, bg=col, scale=0.5)

        # attention pip on the right edge of the box
        self._attn_pip(frame, x + bw + 8, y, tr)

        # mini emotion strip under the box
        if tr.emotions:
            self._mini_emotions(frame, x, y + bh + 8, bw, tr)

        # pose gizmo + gaze vector
        if tr.pose is not None and tr.landmarks is not None:
            self._pose_gizmo(frame, tr)
        self._gaze_vector(frame, tr)
        self._iris_markers(frame, tr)

    def _corner_brackets(self, img, x, y, w, h, color, length, thickness):
        L = max(8, length)
        pts = [
            ((x, y), (x + L, y), (x, y + L)),
            ((x + w, y), (x + w - L, y), (x + w, y + L)),
            ((x, y + h), (x + L, y + h), (x, y + h - L)),
            ((x + w, y + h), (x + w - L, y + h), (x + w, y + h - L)),
        ]
        for corner, h1, h2 in pts:
            cv2.line(img, corner, h1, color, thickness, cv2.LINE_AA)
            cv2.line(img, corner, h2, color, thickness, cv2.LINE_AA)

    def _attn_pip(self, img, x, y, tr: Track):
        h = 60
        U.progress_bar(img, x, y, 6, h, 0.0, Palette.PANEL_LIGHT, radius=3)
        fill = int(h * U.clamp(tr.attention, 0, 1))
        col = U.grade(tr.attention)
        if fill > 1:
            U.panel(img, x, y + (h - fill), 6, fill, col, alpha=0.95,
                    radius=3, border=None)

    def _mini_emotions(self, img, x, y, w, tr: Track):
        seg = max(8, int(w / len(EMOTION_ORDER)) - 3)
        for i, name in enumerate(EMOTION_ORDER):
            v = tr.emotions.get(name, 0.0)
            bx = x + i * (seg + 3)
            bh = 4 + int(18 * U.clamp(v, 0, 1))
            U.panel(img, bx, y + (22 - bh), seg, bh, EMOTION_COLORS[name],
                    alpha=0.9, radius=2, border=None)

    def _pose_gizmo(self, frame, tr: Track):
        if tr.pose is None or tr.pose.rvec is None:
            return
        try:
            nose = tr.landmarks.pt(1)
            origin, ends = pose_axis_endpoints(tr.pose, (nose[0], nose[1]), 60)
            o = (int(origin[0]), int(origin[1]))
            colors = [(0, 0, 255), (0, 255, 0), (255, 120, 0)]  # x,y,z
            for end, c in zip(ends, colors):
                cv2.line(frame, o, (int(end[0]), int(end[1])), c, 2, cv2.LINE_AA)
        except Exception:
            pass

    def _gaze_vector(self, frame, tr: Track):
        if tr.gaze is None or tr.landmarks is None:
            return
        try:
            li = tr.landmarks.pt(LEFT_IRIS)
            ri = tr.landmarks.pt(RIGHT_IRIS)
            mid = ((li[0] + ri[0]) / 2.0, (li[1] + ri[1]) / 2.0)
            scale = 70.0
            end = (mid[0] + (tr.gaze_h or 0.0) * scale,
                   mid[1] + (tr.gaze_v or 0.0) * scale)
            col = Palette.GOOD if tr.gaze.on_screen else Palette.WARN
            U.draw_arrow(frame, mid, end, col, 2, tip=0.35)
        except Exception:
            pass

    def _iris_markers(self, frame, tr: Track):
        if tr.landmarks is None or not tr.landmarks.has_iris:
            return
        for c in (LEFT_IRIS, RIGHT_IRIS):
            p = tr.landmarks.pt(c)
            cv2.circle(frame, (int(p[0]), int(p[1])), 3, Palette.CYAN, -1, cv2.LINE_AA)
            cv2.circle(frame, (int(p[0]), int(p[1])), 5, Palette.TEXT, 1, cv2.LINE_AA)

    def _draw_mesh(self, frame, tr: Track, color):
        pts = tr.landmarks.points.astype(np.int32)
        for p in pts[::2]:
            cv2.circle(frame, (int(p[0]), int(p[1])), 1,
                       U.lerp_color(color, Palette.TEXT, 0.4), -1, cv2.LINE_AA)

    # ================================================================== #
    #  Top status strip
    # ================================================================== #
    def _top_bar(self, frame, tracks, info):
        w = frame.shape[1]
        U.panel(frame, 12, 12, w - 24, 46, Palette.PANEL, alpha=0.78, radius=12)
        U.text(frame, TITLE, (28, 42), 0.66, Palette.ACCENT, 2, font=U.FONT_DUPLEX)

        fps = info.get("fps", 0.0)
        status = info.get("analyzer_status", "")
        n = len(tracks)
        right = [
            (f"FPS {fps:4.1f}", U.grade(U.clamp(fps / 30.0, 0, 1))),
            (f"FACES {n}", Palette.TEXT),
            (f"AI {status.upper()}",
             Palette.GOOD if status == "online" else Palette.TEXT_DIM),
            (time.strftime("%H:%M:%S"), Palette.TEXT_DIM),
        ]
        x = w - 28
        for label, col in reversed(right):
            tw, _ = U.text_size(label, 0.52, 1)
            x -= tw + 22
            U.text(frame, label, (x, 41), 0.52, col, 1)
            cv2.circle(frame, (x - 11, 35), 3, col, -1, cv2.LINE_AA)

    # ================================================================== #
    #  Right focus dossier
    # ================================================================== #
    def _focus_panel(self, frame, tr: Track, info):
        h, w = frame.shape[:2]
        pw = self.panel_w
        px = w - pw - 14
        py = 70
        ph = h - py - 64
        U.panel(frame, px, py, pw, ph, Palette.PANEL, alpha=0.82, radius=16)

        col = emotion_color(tr.dominant_emotion) if tr.emotions else Palette.ACCENT
        ix = px + 18
        iw = pw - 36
        y = py + 16

        # header
        U.text(frame, f"SUBJECT #{tr.id}", (ix, y + 12), 0.6, Palette.TEXT, 2,
               font=U.FONT_DUPLEX)
        cv2.circle(frame, (px + pw - 24, y + 6), 6, col, -1, cv2.LINE_AA)
        y += 28
        U.text(frame, f"tracked {tr.age_seconds:4.0f}s   |   focus {tr.focus*100:3.0f}%",
               (ix, y), 0.44, Palette.TEXT_DIM, 1)
        y += 16
        cv2.line(frame, (ix, y), (ix + iw, y), Palette.OUTLINE, 1, cv2.LINE_AA)
        y += 14

        # identity attributes
        y = self._identity_block(frame, tr, ix, iw, y)
        y += 6

        # attention + engagement gauges
        y = self._gauges(frame, tr, ix, iw, y)
        y += 8

        # emotion bars
        y = self._emotion_bars(frame, tr, ix, iw, y)
        y += 6

        # head pose + gaze + blink
        y = self._kinetics(frame, tr, ix, iw, y)

    def _identity_block(self, frame, tr, x, w, y):
        a = tr.attrs
        mood = tr.dominant_emotion.upper() if tr.dominant_emotion else "…"
        if a is not None:
            age = f"~{a.age}" if a.age is not None else "—"
            gend = f"{a.gender or '—'}"
            if a.gender_conf:
                gend += f" {a.gender_conf*100:.0f}%"
            rows = [("AGE", age), ("GENDER", gend), ("MOOD", mood)]
        else:
            rows = [("AGE", "…"), ("GENDER", "…"), ("MOOD", mood)]
        colw = w // 3
        for i, (k, v) in enumerate(rows):
            cx = x + i * colw
            U.text(frame, k, (cx, y + 10), 0.40, Palette.TEXT_DIM, 1)
            U.text(frame, v, (cx, y + 30), 0.52, Palette.TEXT, 1, font=U.FONT_DUPLEX)
        return y + 40

    def _gauges(self, frame, tr, x, w, y):
        r = 40
        cy = y + r + 6
        # attention
        cx1 = x + w // 4
        U.ring_gauge(frame, cx1, cy, r, tr.attention, U.grade(tr.attention), 9)
        U.text(frame, f"{tr.attention*100:.0f}", (cx1 - 18, cy + 6), 0.7,
               Palette.TEXT, 2, font=U.FONT_DUPLEX)
        U.text(frame, "ATTENTION", (cx1 - 36, cy + r + 16), 0.42, Palette.TEXT_DIM, 1)
        # engagement
        cx2 = x + 3 * w // 4
        U.ring_gauge(frame, cx2, cy, r, tr.engagement, U.grade(tr.engagement), 9)
        U.text(frame, f"{tr.engagement*100:.0f}", (cx2 - 18, cy + 6), 0.7,
               Palette.TEXT, 2, font=U.FONT_DUPLEX)
        U.text(frame, "ENGAGEMENT", (cx2 - 42, cy + r + 16), 0.42, Palette.TEXT_DIM, 1)
        # attention sparkline
        sy = cy + r + 24
        U.sparkline(frame, x, sy, w, 26, list(tr.hist_attention),
                    U.grade(tr.attention), 0.0, 1.0)
        return sy + 30

    def _emotion_bars(self, frame, tr, x, w, y):
        U.text(frame, "EMOTION SPECTRUM", (x, y + 8), 0.42, Palette.TEXT_DIM, 1)
        y += 18
        if not tr.emotions:
            U.text(frame, "awaiting analysis…", (x, y + 8), 0.42, Palette.TEXT_DIM, 1)
            return y + 16
        rowh = 16
        order = sorted(EMOTION_ORDER, key=lambda k: tr.emotions.get(k, 0), reverse=True)
        for name in order:
            v = tr.emotions.get(name, 0.0)
            U.text(frame, name[:3].upper(), (x, y + 11), 0.40, Palette.TEXT, 1)
            U.progress_bar(frame, x + 38, y + 2, w - 84, 10, v, EMOTION_COLORS[name])
            U.text(frame, f"{v*100:4.0f}%", (x + w - 40, y + 11), 0.40,
                   Palette.TEXT_DIM, 1)
            y += rowh
        return y

    def _kinetics(self, frame, tr, x, w, y):
        cv2.line(frame, (x, y), (x + w, y), Palette.OUTLINE, 1, cv2.LINE_AA)
        y += 14
        U.text(frame, "HEAD POSE", (x, y + 8), 0.42, Palette.TEXT_DIM, 1)
        y += 18
        for axis, val, rng in (("YAW", tr.yaw, 45.0), ("PITCH", tr.pitch, 35.0),
                               ("ROLL", tr.roll, 35.0)):
            v = val if val is not None else 0.0
            norm = U.clamp((v + rng) / (2 * rng), 0, 1)
            U.text(frame, axis, (x, y + 10), 0.40, Palette.TEXT, 1)
            # center-zero bar
            bx, bw = x + 48, w - 110
            U.panel(frame, bx, y + 2, bw, 9, Palette.PANEL_LIGHT, 0.9, 4, border=None)
            cv2.line(frame, (bx + bw // 2, y), (bx + bw // 2, y + 13),
                     Palette.OUTLINE, 1, cv2.LINE_AA)
            mark = bx + int(bw * norm)
            cv2.circle(frame, (mark, y + 6), 4, Palette.ACCENT, -1, cv2.LINE_AA)
            U.text(frame, f"{v:+5.0f}", (x + w - 50, y + 10), 0.40, Palette.TEXT_DIM, 1)
            y += 16

        # gaze + blink line
        y += 4
        gh = tr.gaze_h or 0.0
        gv = tr.gaze_v or 0.0
        on = "ON-SCREEN" if (tr.gaze and tr.gaze.on_screen) else "AVERTED"
        gcol = Palette.GOOD if (tr.gaze and tr.gaze.on_screen) else Palette.WARN
        U.text(frame, f"GAZE {on}", (x, y + 8), 0.42, gcol, 1)
        U.text(frame, f"h{gh:+.2f} v{gv:+.2f}", (x + w - 110, y + 8), 0.40,
               Palette.TEXT_DIM, 1)
        y += 18
        U.text(frame, f"BLINKS {tr.blink_count}", (x, y + 8), 0.42, Palette.TEXT, 1)
        U.text(frame, f"{tr.blink_rate:4.1f}/min", (x + 120, y + 8), 0.40,
               Palette.TEXT_DIM, 1)
        U.text(frame, f"EAR {tr.ear:.2f}", (x + w - 90, y + 8), 0.40,
               Palette.TEXT_DIM, 1)
        return y + 14

    def _affect_panel(self, frame, tr: Track):
        """Standalone bottom-left affective-state circumplex panel."""
        h, w = frame.shape[:2]
        pw, ph = 258, 288
        px, py = 14, h - ph - 52
        U.panel(frame, px, py, pw, ph, Palette.PANEL, alpha=0.82, radius=16)
        U.text(frame, "AFFECTIVE STATE", (px + 16, py + 26), 0.5, Palette.TEXT, 1,
               font=U.FONT_DUPLEX)
        U.text(frame, "Russell valence / arousal", (px + 16, py + 44), 0.36,
               Palette.TEXT_DIM, 1)

        r = 76
        cx = px + pw // 2
        cy = py + 62 + r
        cv2.circle(frame, (cx, cy), r, Palette.OUTLINE, 1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), r // 2, Palette.GRID, 1, cv2.LINE_AA)
        cv2.line(frame, (cx - r, cy), (cx + r, cy), Palette.GRID, 1, cv2.LINE_AA)
        cv2.line(frame, (cx, cy - r), (cx, cy + r), Palette.GRID, 1, cv2.LINE_AA)

        # quadrant cues
        U.text(frame, "tense", (cx - r + 2, cy - r - 6), 0.34, Palette.BAD, 1)
        U.text(frame, "excited", (cx + 18, cy - r - 6), 0.34, Palette.GOOD, 1)
        U.text(frame, "down", (cx - r + 2, cy + r + 15), 0.34, Palette.TEXT_DIM, 1)
        U.text(frame, "calm", (cx + 30, cy + r + 15), 0.34, Palette.WARN, 1)
        U.text(frame, "+A", (cx + 5, cy - r + 13), 0.32, Palette.TEXT_DIM, 1)
        U.text(frame, "+V", (cx + r - 22, cy - 6), 0.32, Palette.TEXT_DIM, 1)

        # fading trail
        trail = list(tr.hist_va)
        for i, (v, a) in enumerate(trail):
            t = (i + 1) / max(1, len(trail))
            tx = int(cx + U.clamp(v, -1, 1) * r)
            ty = int(cy - U.clamp(a, -1, 1) * r)
            cv2.circle(frame, (tx, ty), 2,
                       U.lerp_color(Palette.PANEL_LIGHT, Palette.ACCENT_2, t),
                       -1, cv2.LINE_AA)
        # current affect point
        tx = int(cx + U.clamp(tr.valence, -1, 1) * r)
        ty = int(cy - U.clamp(tr.arousal, -1, 1) * r)
        cv2.circle(frame, (tx, ty), 7, Palette.ACCENT, -1, cv2.LINE_AA)
        cv2.circle(frame, (tx, ty), 9, Palette.TEXT, 1, cv2.LINE_AA)

        # readout (stacked, full width)
        U.text(frame, tr.affect_label.upper(), (px + 16, py + ph - 34), 0.5,
               Palette.ACCENT, 1, font=U.FONT_DUPLEX)
        U.text(frame, f"VALENCE {tr.valence:+.2f}    AROUSAL {tr.arousal:+.2f}",
               (px + 16, py + ph - 14), 0.42, Palette.TEXT_DIM, 1)

    # ================================================================== #
    #  Facial symmetry
    # ================================================================== #
    def _symmetry_overlay(self, frame, tr: Track):
        """Subtle facial midline + asymmetric-region markers on the focus face."""
        if tr.landmarks is None:
            return
        lm = tr.landmarks
        try:
            p0 = np.array(lm.pt(10), dtype=np.float64)   # forehead top
            p1 = np.array(lm.pt(152), dtype=np.float64)  # chin
        except Exception:
            return
        n = 14
        for i in range(0, n, 2):                          # dashed midline
            a = p0 + (p1 - p0) * (i / n)
            b = p0 + (p1 - p0) * ((i + 1) / n)
            cv2.line(frame, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])),
                     Palette.ACCENT, 1, cv2.LINE_AA)
        if tr.asym is not None and tr.sym_mouth < 90:     # flag a lopsided mouth
            for idx in MOUTH_CORNERS:
                p = lm.pt(idx)
                cv2.circle(frame, (int(p[0]), int(p[1])), 4,
                           Palette.ACCENT_2, 1, cv2.LINE_AA)

    def _symmetry_panel(self, frame, tr: Track):
        h, w = frame.shape[:2]
        pw, ph = 286, 288
        px, py = 14 + 258 + 12, h - ph - 52   # docked right of the affect panel
        U.panel(frame, px, py, pw, ph, Palette.PANEL, alpha=0.82, radius=16)
        U.text(frame, "FACIAL SYMMETRY", (px + 16, py + 26), 0.5, Palette.TEXT, 1,
               font=U.FONT_DUPLEX)
        U.text(frame, "bilateral mirror-residual", (px + 16, py + 44), 0.36,
               Palette.TEXT_DIM, 1)

        # overall ring + verdict
        r = 40
        cx, cy = px + 56, py + 106
        grade = U.grade(tr.sym / 100.0)
        U.ring_gauge(frame, cx, cy, r, tr.sym / 100.0, grade, 9)
        U.text(frame, f"{tr.sym:.0f}", (cx - 18, cy + 6), 0.7, Palette.TEXT, 2,
               font=U.FONT_DUPLEX)
        U.text(frame, "SYM", (cx - 16, cy + r + 14), 0.4, Palette.TEXT_DIM, 1)

        label = tr.asym.label.upper() if tr.asym else "ANALYZING…"
        conf = tr.asym.confidence if tr.asym else 0.0
        U.text(frame, label, (px + 110, py + 96), 0.46, grade, 1)
        U.text(frame, f"confidence {conf * 100:.0f}%", (px + 110, py + 118), 0.4,
               Palette.TEXT_DIM, 1)
        if conf < 0.55:
            U.text(frame, "turn to face camera", (px + 110, py + 138), 0.4,
                   Palette.WARN, 1)

        # per-region rows
        rows = [
            ("MOUTH", tr.sym_mouth, tr.asym.mouth_side if tr.asym else "—", "^"),
            ("EYES", tr.sym_eyes, tr.asym.eye_side if tr.asym else "—", "v"),
            ("BROWS", tr.sym_brows, tr.asym.brow_side if tr.asym else "—", "^"),
            ("FORM", tr.sym_structure, "—", ""),
        ]
        y = py + 168
        for name, val, side, glyph in rows:
            self._sym_row(frame, px + 16, y, pw - 32, name, val, side, glyph)
            y += 27

    def _sym_row(self, frame, x, y, w, name, val, side, glyph):
        U.text(frame, name, (x, y + 11), 0.42, Palette.TEXT, 1)
        bx, bw = x + 62, w - 62 - 60
        U.progress_bar(frame, bx, y + 2, bw, 10, val / 100.0, U.grade(val / 100.0))
        U.text(frame, f"{val:3.0f}", (bx + bw + 8, y + 11), 0.42, Palette.TEXT_DIM, 1)
        if side not in ("—", ""):
            U.text(frame, f"{side[0]}{glyph}", (x + w - 22, y + 11), 0.42,
                   Palette.ACCENT_2, 1)

    # ================================================================== #
    #  Bottom hints + REC
    # ================================================================== #
    def _bottom_bar(self, frame, info):
        h, w = frame.shape[:2]
        hint = ("Q quit   |   M mesh   |   H hints   |   R record   |   "
                "S snapshot   |   TAB cycle subject   |   SPACE pause")
        U.panel(frame, 12, h - 44, w - 24, 32, Palette.PANEL, alpha=0.7, radius=10)
        U.text(frame, hint, (28, h - 23), 0.46, Palette.TEXT_DIM, 1)
        if info.get("paused"):
            U.text(frame, "PAUSED", (w - 110, h - 23), 0.5, Palette.WARN, 2)

    def _rec_flash(self, frame, info):
        if int(time.time() * 2) % 2 == 0:
            cv2.circle(frame, (32, 84), 8, Palette.BAD, -1, cv2.LINE_AA)
            U.text(frame, "REC", (46, 90), 0.5, Palette.BAD, 2)
