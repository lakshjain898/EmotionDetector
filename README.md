# Neural Emotion & Attention Engine

A real-time, multi-face facial-perception HUD that turns a plain webcam into a
cinematic affective-computing dashboard. It runs **fully offline on CPU**.

What started as a 70-line "draw a box and a label" script is now a modular
perception stack that fuses six signals per face, every frame:

| Stage | What it does | Tech |
|-------|--------------|------|
| **Face mesh** | 468 dense landmarks + iris, multi-face | MediaPipe Tasks |
| **Emotion / Age / Gender** | 7-class emotion vector + age & gender estimate | ONNX Runtime (off-thread) |
| **Head pose** | yaw / pitch / roll in 3D | landmark geometry |
| **Gaze & blink** | iris-based gaze vector, Eye-Aspect-Ratio blink detection, blink rate | geometry |
| **Facial symmetry** | per-region (mouth/eyes/brows/structure) bilateral asymmetry scores + dominant side | mirror-residual |
| **Attention + Engagement** | fused, explainable 0–100 scores | heuristic model |
| **Affect** | valence/arousal projection on the emotion circumplex | psychology model |

…and renders it all as an animated HUD with per-face augmented overlays and a
right-hand "dossier" for the focused subject.

## Highlights

- **Multi-face** stable identity tracking (IOU tracker) — every person gets a
  persistent `#id`, their own smoothed metrics and history.
- **TensorFlow-free** — emotion/age/gender run on ONNX Runtime in a background
  worker, so the capture/render loop stays smooth (30 FPS) no matter how slow
  inference is. No TensorFlow, no GPU, no cloud.
- **Sci-fi overlays** — animated corner brackets, a 3D head-pose gizmo, a live
  gaze vector, iris markers, per-face emotion micro-bars and an attention pip.
- **Focus dossier** — ring gauges for attention & engagement, a sorted emotion
  spectrum, head-pose dials, blink dynamics, and a **valence/arousal
  circumplex** with a fading affect trail.
- **Facial symmetry analysis** — a pose-corrected, mirror-residual model scores
  bilateral symmetry per region (mouth/eyes/brows/bone structure), flags which
  side dominates an expressive asymmetry (e.g. a left-raised smirk or a winked
  eye), and reports a confidence that drops as the head turns away.
- **Graceful degradation** — no onnxruntime or no models? Geometry, gaze, blink
  and attention keep working. Run `--no-emotion` for a blazing-fast pure-geometry
  mode.
- **Recording & snapshots** — capture the annotated feed to `recordings/` or a
  PNG to `captures/`.

## Install

> MediaPipe wheels are most reliable on **Python 3.10 / 3.11**. The stack is
> **TensorFlow-free** — just OpenCV, NumPy, MediaPipe and ONNX Runtime.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

On first run the engine auto-downloads its models into `./models/` (~90 MB
total: the MediaPipe `face_landmarker.task` and three small ONNX models for
emotion/age/gender). After that it runs fully offline.

## Run

```bash
python main.py                       # default camera, 1280x720
python main.py --camera 1            # pick a different webcam
python main.py --width 1920 --height 1080
python main.py --max-faces 6         # analyse a small crowd
python main.py --no-emotion          # geometry/attention only — very fast
```

## Controls

Focus the window, then:

| Key | Action |
|-----|--------|
| `Q` / `Esc` | quit |
| `M` | toggle the dense face mesh |
| `H` | toggle the control hints |
| `R` | start/stop recording the annotated feed |
| `S` | save an annotated snapshot |
| `SPACE` | pause / resume |
| `TAB` | cycle which subject the dossier focuses on |

## How the scores work

These are **explainable heuristics**, not a black box:

- **Attention** blends how *frontal* the head is (Gaussian falloff on
  yaw/pitch/roll), whether the *gaze* points at the screen (iris offset), and
  *alertness* (eyes open + a healthy blink rate band).
- **Engagement** adds emotional *affect* — intensity and positivity derived from
  the emotion vector — plus pose *stability* over time.
- **Affect** maps the 7-class emotion distribution onto Russell's
  valence/arousal circumplex, giving a single interpretable point ("excited",
  "calm", "tense", "subdued").
- **Facial symmetry** builds a roll-corrected, scale-normalised face frame,
  estimates the midline from on-axis landmarks, then reflects each known
  symmetric landmark pair across the midline and measures the residual to its
  partner. Zero residual = perfect symmetry. Region scores (mouth, eyes via
  Eye-Aspect-Ratio, brows, and stable bone/soft-tissue structure) and an
  overall index are reported 0–100, with a **confidence** that falls off with
  head yaw/pitch because 2-D asymmetry is contaminated by head rotation.

All metrics are temporally smoothed (EMA) per tracked face.

## Project layout

```
main.py                  CLI entry point
emotion_hud/
├── config.py            tunables, palette, emotion→color/affect maps
├── capture.py           threaded webcam reader
├── landmarks.py         MediaPipe Tasks face-landmarker + model auto-download
├── geometry.py          head pose, gaze, Eye-Aspect-Ratio
├── asymmetry.py         bilateral facial-symmetry (mirror-residual) scoring
├── attention.py         fused attention/engagement + affect model
├── face_analyzer.py     off-thread ONNX emotion/age/gender worker
├── tracker.py           IOU multi-face tracker + smoothed per-face state
├── hud.py               cinematic HUD renderer
├── engine.py            the real-time orchestration loop
└── utils.py             drawing primitives (panels, gauges, sparklines…)
```

## Notes & tuning

- Everything tunable lives in [`emotion_hud/config.py`](emotion_hud/config.py):
  smoothing weights, blink threshold, analysis cadence, history length, colors.
- Head-pose angles are computed geometrically so a frontal face reads ~0° on
  each axis (robust to the solvePnP 180° ambiguity).
- If your camera index is wrong you'll get a clear error — try `--camera 1/2`.
- CPU-only by design (ONNX Runtime). Age estimates from the lightweight age
  model are approximate — treat them as a ballpark, not a birthday.
