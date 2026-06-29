#!/usr/bin/env python3
"""
Neural Emotion & Attention Engine
=================================

A real-time, multi-face facial-perception HUD. It fuses:

  * Dense 468-point face mesh tracking (MediaPipe)
  * Emotion / age / gender / ethnicity inference (DeepFace, off-thread)
  * 3D head-pose estimation (yaw / pitch / roll)
  * Iris-based gaze direction & blink detection
  * A fused attention + engagement scoring model
  * A valence/arousal affective-state projection
  * A cinematic heads-up display

Everything runs offline on CPU. Run it and look into your webcam.

    python main.py
    python main.py --camera 1 --width 1920 --height 1080
    python main.py --no-emotion           # geometry/attention only (very fast)

Controls (focus the window):
    Q / Esc   quit            M   toggle face mesh       H   toggle hints
    R         record video    S   snapshot               SPACE pause
    TAB       cycle the focused subject
"""
from __future__ import annotations

import argparse
import sys

from emotion_hud import __version__
from emotion_hud.config import EngineConfig


def parse_args(argv=None) -> EngineConfig:
    p = argparse.ArgumentParser(
        prog="emotion-engine",
        description="Real-time multi-face emotion + attention HUD.")
    p.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    p.add_argument("--width", type=int, default=1280, help="capture width")
    p.add_argument("--height", type=int, default=720, help="capture height")
    p.add_argument("--fps", type=int, default=30, help="target capture FPS")
    p.add_argument("--max-faces", type=int, default=4, help="max simultaneous faces")
    p.add_argument("--no-mirror", action="store_true", help="disable selfie mirror")
    p.add_argument("--no-emotion", "--no-deepface", dest="no_emotion",
                   action="store_true",
                   help="disable emotion/age/gender analysis (geometry only)")
    p.add_argument("--mesh", action="store_true", help="start with mesh visible")
    p.add_argument("--version", action="version",
                   version=f"Neural Emotion & Attention Engine {__version__}")
    a = p.parse_args(argv)

    return EngineConfig(
        camera_index=a.camera,
        frame_width=a.width,
        frame_height=a.height,
        target_fps=a.fps,
        max_faces=a.max_faces,
        mirror=not a.no_mirror,
        enable_emotion=not a.no_emotion,
        show_mesh=a.mesh,
    )


def main(argv=None) -> int:
    cfg = parse_args(argv)
    try:
        from emotion_hud.engine import Engine
    except ImportError as exc:
        print("[FATAL] Missing dependencies:", exc)
        print("        Install them with:  pip install -r requirements.txt")
        return 1

    print("=" * 60)
    print(f"  NEURAL EMOTION & ATTENTION ENGINE  v{__version__}")
    print("=" * 60)
    try:
        Engine(cfg).run()
    except RuntimeError as exc:
        print("[FATAL]", exc)
        print("        Install dependencies with:  pip install -r requirements.txt")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
