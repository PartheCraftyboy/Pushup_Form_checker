# Edge-AI Gym Form Checker

Real-time rep counter and exercise-form checker using a live webcam feed.
Develop on a laptop (MediaPipe), then deploy to a **Jetson Nano** (jetson-inference `poseNet`, TensorRT).

```
 Webcam ──► Camera thread ──► Pose model @ X fps ──► Joint angles ──► Rep state machine ──► Overlay / buzzer
 (P2D)      (newest frame)     (D2D: Edge-AI)         (EMA smoothed)    + form rules           (D2P)
```

## Run (laptop)

```bash
uv sync
uv run gymform --exercise pushup --fps 15 --mirror
uv run gymform --exercise pushup --source workout.mp4    # test on a video file
uv run pytest                                            # unit tests
```

Keys: `q` quit · `r` reset · `1` push-up · `2` curl

| Flag | Meaning |
|---|---|
| `--fps X` | processing rate (the frame-rate limiter) |
| `--backend mediapipe\|posenet` | pose model backend |
| `--model lite\|full\|heavy` | MediaPipe model size (accuracy vs speed) |
| `--headless` | no window, print rep events (for SSH on the Jetson) |
| `--buzzer-pin N` | Jetson BOARD pin that beeps on a bad rep |

**Camera placement:** stand **side-on** to the camera with your whole body in frame.

## Exercises

| Exercise | Counting angle | Up / down thresholds | Form rules |
|---|---|---|---|
| Push-up | elbow (shoulder-elbow-wrist) | 155° / 90° | body line < 160° → hips sagging / too high (knee used if ankle is out of frame; model estimate if both are) |
| Bicep curl | elbow | 150° / 55° | elbow drifting from torso, torso swing |

A rep counts only on a full **UP → DOWN → UP** cycle. The gap between the two thresholds
(hysteresis) stops jitter from adding reps. Leaving the top and returning without reaching
the bottom counts as a **half rep**, and it isn't counted.

## Score recorded videos

```bash
uv run python score_videos.py *.mp4        # annotated copies are saved in output/
```

Draws the joints, the lines between them, a rep counter and a **form percentage** (push-ups).
The percentage uses only the body line (shoulder-hip-ankle): 170° or straighter = 100 %,
140° or less = 0 %, linear in between. Frames where the torso is more than 45° from level
are not scored or counted. A `~` means both leg joints were off-screen, so the score relies on
the model's guess. It is a rule-based estimate and does not judge depth, elbows or head position.

## Deploy on Jetson Nano

```bash
git clone --recursive --depth=1 https://github.com/dusty-nv/jetson-inference
cd jetson-inference
./docker/run.sh --volume ~/gym_form_checker:/gym       # container with poseNet + TensorRT
cd /gym && pip3 install -e . --no-deps
python3 -m gymform.app --backend posenet --fps 10 --headless --buzzer-pin 12
```

Benchmark for the report:
```bash
sudo nvpmodel -m 1 && python3 -m gymform.app --backend posenet --headless   # 5 W
sudo nvpmodel -m 0 && sudo jetson_clocks && ...                            # 10 W MAXN
sudo tegrastats                                                            # power / GPU / temperature
```
