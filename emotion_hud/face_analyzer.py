"""Off-thread facial-attribute analysis on ONNX Runtime (no TensorFlow).

Emotion / age / gender inference is much slower than the capture + landmark
loop, so it runs in a background worker. The main thread publishes the latest
face crops; the worker analyses them and publishes results back, keyed by track
id. Nothing in the render loop ever blocks on inference.

Models (downloaded once, then fully offline):
  * emotion : FER+ (emotion-ferplus-8.onnx)        — 8-class, folded to our 7
  * gender  : GoogleNet gender (gender_googlenet.onnx)
  * age     : GoogleNet age  (age_googlenet.onnx)   — reported as expected value

If onnxruntime or a model is unavailable the analyzer degrades gracefully:
emotion is the priority; any model that loads contributes, the rest are skipped.
"""
from __future__ import annotations

import os
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, Optional

import cv2
import numpy as np

from .config import EMOTION_ORDER

# --- model registry -------------------------------------------------------- #
_ZOO = ("https://media.githubusercontent.com/media/onnx/models/main/validated/"
        "vision/body_analysis/")
MODELS = {
    "emotion": ("emotion-ferplus-8.onnx", _ZOO + "emotion_ferplus/model/emotion-ferplus-8.onnx"),
    "gender":  ("gender_googlenet.onnx",  _ZOO + "age_gender/models/gender_googlenet.onnx"),
    "age":     ("age_googlenet.onnx",     _ZOO + "age_gender/models/age_googlenet.onnx"),
}

# FER+ output order -> contribution to our 7 emotions (contempt folds to disgust)
_FER = ["neutral", "happiness", "surprise", "sadness", "anger", "disgust",
        "fear", "contempt"]
_GENDERS = ["Male", "Female"]
_AGE_MIDS = np.array([1, 5, 10, 18, 29, 41, 51, 75], dtype=np.float32)


@dataclass
class FaceAttributes:
    emotions: Dict[str, float] = field(default_factory=dict)  # 0..1 per emotion
    dominant_emotion: str = ""
    age: Optional[int] = None
    gender: str = ""
    gender_conf: float = 0.0
    race: str = ""            # not produced by the ONNX stack (shown as "—")
    race_conf: float = 0.0
    updated: float = 0.0


def _models_dir() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(os.path.dirname(here), "models")


def _ensure_model(filename: str, url: str) -> str:
    for cand in (os.environ.get("EMOTION_HUD_MODEL_DIR", ""), _models_dir(),
                 os.path.join(os.getcwd(), "models")):
        if cand:
            p = os.path.join(cand, filename)
            if os.path.isfile(p):
                return p
    dst = os.path.join(_models_dir(), filename)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    print(f"[setup] downloading {filename} …")
    urllib.request.urlretrieve(url, dst)
    print(f"[setup] {filename} ready ({os.path.getsize(dst) // (1024*1024)} MB).")
    return dst


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / max(1e-9, e.sum())


class FaceAnalyzer:
    """Background ONNX worker with a single-slot 'latest job' mailbox per track."""

    def __init__(self, enabled=True, min_interval=0.35):
        self.min_interval = min_interval
        self.enabled = enabled
        self.available = False
        self.status = "disabled"

        self._lock = threading.Lock()
        self._jobs: Dict[int, np.ndarray] = {}
        self._results: Dict[int, FaceAttributes] = {}
        self._last_done: Dict[int, float] = {}
        self._stop = threading.Event()
        self._sessions: Dict[str, object] = {}
        self._io: Dict[str, tuple] = {}     # name -> (input_name, output_name)
        self._thread: Optional[threading.Thread] = None

        if self.enabled:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    # -- public API -------------------------------------------------------- #
    def submit(self, track_id: int, crop: np.ndarray) -> None:
        if not self.enabled or crop is None or crop.size == 0:
            return
        if time.time() - self._last_done.get(track_id, 0.0) < self.min_interval:
            return
        with self._lock:
            self._jobs[track_id] = crop

    def get(self, track_id: int) -> Optional[FaceAttributes]:
        with self._lock:
            return self._results.get(track_id)

    def forget(self, track_id: int) -> None:
        with self._lock:
            self._jobs.pop(track_id, None)
            self._results.pop(track_id, None)
            self._last_done.pop(track_id, None)

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    # -- worker ------------------------------------------------------------ #
    def _lazy_init(self) -> bool:
        if self._sessions:
            return True
        try:
            import onnxruntime as ort  # noqa: WPS433 (lazy import on purpose)
        except Exception as exc:
            self.enabled = False
            self.status = f"unavailable ({type(exc).__name__})"
            print("[AI] emotion analysis disabled: onnxruntime not installed "
                  "(pip install onnxruntime).")
            return False

        self.status = "loading models…"
        loaded = []
        for key, (fname, url) in MODELS.items():
            try:
                path = _ensure_model(fname, url)
                sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
                self._sessions[key] = sess
                self._io[key] = (sess.get_inputs()[0].name,
                                 sess.get_outputs()[0].name)
                loaded.append(key)
            except Exception as exc:  # noqa: BLE001
                print(f"[AI] {key} model unavailable: {type(exc).__name__}")

        if "emotion" not in self._sessions:
            self.enabled = False
            self.status = "unavailable (no models)"
            return False
        self.available = True
        self.status = "online"
        return True

    def _run(self):
        if not self._lazy_init():
            return
        while not self._stop.is_set():
            with self._lock:
                if not self._jobs:
                    job = None
                else:
                    tid = next(iter(self._jobs))
                    job = (tid, self._jobs.pop(tid))
            if job is None:
                time.sleep(0.005)
                continue
            tid, crop = job
            attrs = self._analyze(crop)
            if attrs is not None:
                now = time.time()
                attrs.updated = now
                with self._lock:
                    self._results[tid] = attrs
                    self._last_done[tid] = now

    # -- inference --------------------------------------------------------- #
    def _run_model(self, key: str, blob: np.ndarray) -> Optional[np.ndarray]:
        sess = self._sessions.get(key)
        if sess is None:
            return None
        in_name, out_name = self._io[key]
        try:
            return sess.run([out_name], {in_name: blob})[0][0]
        except Exception:
            return None

    def _analyze(self, crop: np.ndarray) -> Optional[FaceAttributes]:
        attrs = FaceAttributes()

        # emotion (grayscale 64x64)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (64, 64)).astype(np.float32).reshape(1, 1, 64, 64)
        logits = self._run_model("emotion", gray)
        if logits is None:
            return None
        p = _softmax(logits)
        emo = {
            "angry": float(p[4]),
            "disgust": float(p[5] + p[7]),   # fold contempt into disgust
            "fear": float(p[6]),
            "happy": float(p[1]),
            "sad": float(p[3]),
            "surprise": float(p[2]),
            "neutral": float(p[0]),
        }
        s = sum(emo.values()) or 1.0
        attrs.emotions = {k: v / s for k, v in emo.items()}
        attrs.dominant_emotion = max(attrs.emotions, key=attrs.emotions.get)

        # age / gender (BGR 224x224, ImageNet-style mean)
        blob = cv2.dnn.blobFromImage(crop, 1.0, (224, 224), (104, 117, 123),
                                     swapRB=False)
        g = self._run_model("gender", blob)
        if g is not None:
            gp = _softmax(g)
            idx = int(np.argmax(gp))
            attrs.gender = _GENDERS[idx]
            attrs.gender_conf = float(gp[idx])
        a = self._run_model("age", blob)
        if a is not None:
            ap = _softmax(a)
            attrs.age = int(round(float(np.dot(ap, _AGE_MIDS))))

        return attrs
