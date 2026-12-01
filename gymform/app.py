"""Main loop: webcam -> pose model (at X fps) -> rep counter + form check -> overlay.

Run:  uv run gymform --exercise pushup --fps 15
Keys: q quit | r reset | 1 pushup | 2 curl
"""

from __future__ import annotations

import argparse
import threading
import time

import cv2

from .backends import make_backend
from .exercises import EXERCISES
from .feedback import Buzzer
from .overlay import draw_hud, draw_pose


class LatestFrameCamera:
    """Reads the camera on a background thread and keeps only the newest frame.

    Without this, OpenCV buffers frames and, when inference is slower than the
    camera, the display lags further and further behind real time.
    """

    def __init__(self, source, width: int, height: int):
        self.cap = cv2.VideoCapture(source)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open video source {source!r}")
        self.is_file = isinstance(source, str)
        self._frame = None
        self._seq = 0
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        delay = 1.0 / (self.cap.get(cv2.CAP_PROP_FPS) or 30) if self.is_file else 0
        while self._running:
            ok, frame = self.cap.read()
            if not ok:
                self._running = False
                break
            with self._lock:
                self._frame, self._seq = frame, self._seq + 1
            if delay:
                time.sleep(delay)  # play files at real speed

    def read(self, last_seq: int):
        with self._lock:
            if self._seq == last_seq:
                return None, last_seq
            return self._frame.copy(), self._seq

    @property
    def alive(self):
        return self._running

    def release(self):
        self._running = False
        self._thread.join(timeout=1)
        self.cap.release()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Edge-AI gym rep counter & form checker")
    p.add_argument("--exercise", choices=EXERCISES, default="pushup")
    p.add_argument("--source", default="0", help="camera index or video file path")
    p.add_argument("--fps", type=float, default=15.0, help="processing rate (frames/s)")
    p.add_argument("--backend", choices=("mediapipe", "posenet"), default="mediapipe")
    p.add_argument("--model", default=None,
                   help="mediapipe: lite|full|heavy ; posenet: resnet18-body|densenet121-body")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--mirror", action="store_true", help="flip horizontally (selfie view)")
    p.add_argument("--headless", action="store_true", help="no window, print events (SSH on Jetson)")
    p.add_argument("--buzzer-pin", type=int, default=None, help="Jetson BOARD pin for a bad-rep buzzer")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    source = int(args.source) if args.source.isdigit() else args.source

    kwargs = {}
    if args.model:
        kwargs["variant" if args.backend == "mediapipe" else "network"] = args.model
    backend = make_backend(args.backend, **kwargs)
    exercise = EXERCISES[args.exercise]()
    buzzer = Buzzer(args.buzzer_pin)
    cam = LatestFrameCamera(source, args.width, args.height)

    period = 1.0 / args.fps if args.fps > 0 else 0.0
    seq, last_reps, last_msg = 0, 0, ""
    fps_ema, infer_ema = 0.0, 0.0
    prev_t = time.monotonic()
    print(f"[app] backend={backend.name} exercise={exercise.name} target={args.fps} fps")

    try:
        while cam.alive or seq == 0:
            loop_start = time.monotonic()
            frame, seq = cam.read(seq)
            if frame is None:
                time.sleep(0.002)
                continue
            if args.mirror:
                frame = cv2.flip(frame, 1)

            t0 = time.monotonic()
            pose = backend.infer(frame)
            infer_ms = (time.monotonic() - t0) * 1000
            result = exercise.update(pose) if pose else None

            now = time.monotonic()
            inst_fps = 1.0 / max(now - prev_t, 1e-6)
            prev_t = now
            fps_ema = inst_fps if fps_ema == 0 else 0.9 * fps_ema + 0.1 * inst_fps
            infer_ema = infer_ms if infer_ema == 0 else 0.9 * infer_ema + 0.1 * infer_ms

            if exercise.reps != last_reps:
                last_reps = exercise.reps
                if exercise.last_rep_faults:
                    buzzer.beep()
            if result and result.message and result.message != last_msg:
                last_msg = result.message
                if args.headless:
                    print(f"[rep] {result.message}  ({fps_ema:.1f} fps, {infer_ema:.0f} ms)")

            if not args.headless:
                if pose and result:
                    draw_pose(frame, pose, result)
                draw_hud(frame, exercise, result, fps_ema, infer_ema, backend.name)
                cv2.imshow("Gym Form Checker", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r"):
                    exercise.reset()
                    last_reps = 0
                if key in (ord("1"), ord("2")):
                    exercise = list(EXERCISES.values())[key - ord("1")]()
                    last_reps = 0

            # frame-rate limiter: process at most `args.fps` frames per second
            spare = period - (time.monotonic() - loop_start)
            if spare > 0:
                time.sleep(spare)
    except KeyboardInterrupt:
        pass
    finally:
        cam.release()
        backend.close()
        buzzer.close()
        cv2.destroyAllWindows()
        print(f"\n[summary] {exercise.name}: {exercise.reps} reps, "
              f"{exercise.good_reps} good form | avg {fps_ema:.1f} fps, {infer_ema:.0f} ms inference")


if __name__ == "__main__":
    main()
