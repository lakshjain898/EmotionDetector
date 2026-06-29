"""Low-level drawing helpers for the HUD: alpha panels, rounded rectangles,
anti-aliased text with backgrounds, gauges, bars and sparklines.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Deque, Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np

from .config import Palette

BGR = Tuple[int, int, int]
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_DUPLEX = cv2.FONT_HERSHEY_DUPLEX


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_color(c1: BGR, c2: BGR, t: float) -> BGR:
    t = clamp(t, 0.0, 1.0)
    return tuple(int(round(lerp(c1[i], c2[i], t))) for i in range(3))  # type: ignore


def grade(value: float, lo: BGR = Palette.BAD, mid: BGR = Palette.WARN,
          hi: BGR = Palette.GOOD) -> BGR:
    """Map a 0..1 value onto a red->amber->green gradient."""
    value = clamp(value, 0.0, 1.0)
    if value < 0.5:
        return lerp_color(lo, mid, value / 0.5)
    return lerp_color(mid, hi, (value - 0.5) / 0.5)


def rounded_rect_mask(w: int, h: int, radius: int) -> np.ndarray:
    """Return a single-channel mask (0/255) of a rounded rectangle."""
    radius = int(max(0, min(radius, min(w, h) // 2)))
    mask = np.zeros((h, w), dtype=np.uint8)
    if radius == 0:
        mask[:] = 255
        return mask
    cv2.rectangle(mask, (radius, 0), (w - radius, h), 255, -1)
    cv2.rectangle(mask, (0, radius), (w, h - radius), 255, -1)
    for cx, cy in ((radius, radius), (w - radius, radius),
                   (radius, h - radius), (w - radius, h - radius)):
        cv2.circle(mask, (cx, cy), radius, 255, -1)
    return mask


def panel(img: np.ndarray, x: int, y: int, w: int, h: int,
          color: BGR = Palette.PANEL, alpha: float = 0.72,
          radius: int = 14, border: Optional[BGR] = Palette.OUTLINE,
          border_alpha: float = 0.9) -> None:
    """Blend a translucent rounded panel onto the frame (in-place, clipped)."""
    H, W = img.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0:
        return
    sub = img[y0:y1, x0:x1]
    mask = rounded_rect_mask(x1 - x0, y1 - y0, radius)[:, :, None] / 255.0
    fill = np.empty_like(sub)
    fill[:] = color
    img[y0:y1, x0:x1] = (sub * (1 - mask * alpha) + fill * (mask * alpha)).astype(np.uint8)

    if border is not None:
        # Approximate rounded border with a thin stroke.
        overlay = img.copy()
        _stroke_rounded(overlay, x, y, w, h, radius, border, 1)
        cv2.addWeighted(overlay, border_alpha, img, 1 - border_alpha, 0, img)


def _stroke_rounded(img, x, y, w, h, r, color, thick):
    r = int(max(0, min(r, min(w, h) // 2)))
    cv2.line(img, (x + r, y), (x + w - r, y), color, thick, cv2.LINE_AA)
    cv2.line(img, (x + r, y + h), (x + w - r, y + h), color, thick, cv2.LINE_AA)
    cv2.line(img, (x, y + r), (x, y + h - r), color, thick, cv2.LINE_AA)
    cv2.line(img, (x + w, y + r), (x + w, y + h - r), color, thick, cv2.LINE_AA)
    cv2.ellipse(img, (x + r, y + r), (r, r), 180, 0, 90, color, thick, cv2.LINE_AA)
    cv2.ellipse(img, (x + w - r, y + r), (r, r), 270, 0, 90, color, thick, cv2.LINE_AA)
    cv2.ellipse(img, (x + r, y + h - r), (r, r), 90, 0, 90, color, thick, cv2.LINE_AA)
    cv2.ellipse(img, (x + w - r, y + h - r), (r, r), 0, 0, 90, color, thick, cv2.LINE_AA)


def text(img, s, org, scale=0.5, color=Palette.TEXT, thickness=1,
         font=FONT, shadow=True, line=cv2.LINE_AA):
    if shadow:
        cv2.putText(img, s, (org[0] + 1, org[1] + 1), font, scale,
                    (0, 0, 0), thickness + 1, line)
    cv2.putText(img, s, org, font, scale, color, thickness, line)


def text_size(s, scale=0.5, thickness=1, font=FONT):
    (w, h), base = cv2.getTextSize(s, font, scale, thickness)
    return w, h + base


def label_chip(img, s, org, fg=Palette.BG, bg=Palette.ACCENT, scale=0.5,
               pad=6, thickness=1):
    """Draw a filled rounded label chip with text. Returns its width."""
    w, h = text_size(s, scale, thickness)
    x, y = org
    panel(img, x, y - h - pad, w + 2 * pad, h + 2 * pad, bg, alpha=0.95,
          radius=8, border=None)
    text(img, s, (x + pad, y - pad + 2), scale, fg, thickness, shadow=False)
    return w + 2 * pad


def progress_bar(img, x, y, w, h, value, color, bg=Palette.PANEL_LIGHT,
                 radius=4):
    value = clamp(value, 0.0, 1.0)
    panel(img, x, y, w, h, bg, alpha=0.9, radius=radius, border=None)
    fw = int(w * value)
    if fw > 2:
        panel(img, x, y, fw, h, color, alpha=0.95, radius=radius, border=None)


def ring_gauge(img, cx, cy, radius, value, color, thickness=10,
               bg=Palette.PANEL_LIGHT, start=130, sweep=280):
    """Draw a circular gauge filled proportionally to value (0..1)."""
    value = clamp(value, 0.0, 1.0)
    cv2.ellipse(img, (cx, cy), (radius, radius), 0, start, start + sweep,
                bg, thickness, cv2.LINE_AA)
    if value > 0.001:
        cv2.ellipse(img, (cx, cy), (radius, radius), 0, start,
                    start + sweep * value, color, thickness, cv2.LINE_AA)


def sparkline(img, x, y, w, h, values: Sequence[float], color,
              vmin=0.0, vmax=1.0, fill=True):
    if not values:
        return
    panel(img, x, y, w, h, Palette.PANEL_LIGHT, alpha=0.5, radius=6, border=None)
    n = len(values)
    span = max(1e-6, vmax - vmin)
    pts = []
    for i, v in enumerate(values):
        px = x + int(w * (i / max(1, n - 1)))
        py = y + h - int(clamp((v - vmin) / span, 0, 1) * (h - 2)) - 1
        pts.append((px, py))
    arr = np.array(pts, dtype=np.int32)
    if fill and n > 1:
        poly = np.vstack([arr, [[x + w, y + h], [x, y + h]]]).astype(np.int32)
        overlay = img.copy()
        cv2.fillPoly(overlay, [poly], color)
        cv2.addWeighted(overlay, 0.20, img, 0.80, 0, img)
    if n > 1:
        cv2.polylines(img, [arr], False, color, 2, cv2.LINE_AA)


def draw_arrow(img, start, end, color, thickness=2, tip=0.3):
    cv2.arrowedLine(img, (int(start[0]), int(start[1])),
                    (int(end[0]), int(end[1])), color, thickness,
                    cv2.LINE_AA, tipLength=tip)


def vignette(img, strength=0.35):
    """Subtle darkened border for a cinematic feel (in-place)."""
    h, w = img.shape[:2]
    kx = cv2.getGaussianKernel(w, w * 0.55)
    ky = cv2.getGaussianKernel(h, h * 0.55)
    mask = ky @ kx.T
    mask = mask / mask.max()
    mask = (1 - strength) + strength * mask
    img[:] = (img * mask[:, :, None]).astype(np.uint8)


class FPSMeter:
    """Exponential-moving-average FPS estimate."""

    def __init__(self, smoothing: float = 0.9):
        self._t: Optional[float] = None
        self._fps = 0.0
        self._s = smoothing

    def tick(self, now: float) -> float:
        if self._t is not None:
            dt = now - self._t
            if dt > 0:
                inst = 1.0 / dt
                self._fps = self._s * self._fps + (1 - self._s) * inst
        self._t = now
        return self._fps

    @property
    def value(self) -> float:
        return self._fps
