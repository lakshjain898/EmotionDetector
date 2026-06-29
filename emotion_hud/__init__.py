"""
Neural Emotion & Attention Engine
=================================

A modular, real-time facial perception stack that fuses:

* Multi-face detection & dense 468-point landmark tracking (MediaPipe)
* Emotion / age / gender / ethnicity inference (DeepFace, run off-thread)
* 3D head-pose estimation (solvePnP)
* Iris-based gaze estimation & blink detection (Eye Aspect Ratio)
* A fused attention + engagement scoring model
* A valence / arousal affective-state projection
* A cinematic heads-up-display renderer

Everything runs offline on CPU. Emotion analysis is optional and degrades
gracefully if DeepFace / its models are unavailable.
"""

__version__ = "2.0.0"
__all__ = ["__version__"]
