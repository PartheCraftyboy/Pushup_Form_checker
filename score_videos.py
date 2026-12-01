"""Annotate recorded push-up videos with joints, limb lines and a form percentage.

Run:  uv run python score_videos.py video1.mp4 video2.mp4
Annotated copies (no audio) are written to output/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from gymform.backends import make_backend
from gymform.exercises import PushUp
from gymform.geometry import EMA
from gymform.overlay import DARK, GREEN, GREY, RED, WHITE, YELLOW, draw_pose

FONT = cv2.FONT_HERSHEY_SIMPLEX


def meter_color(percent: float):
    return GREEN if percent >= 80 else YELLOW if percent >= 50 else RED


def draw_panel(frame, exercise, result, percent):
    """Top-left panel: rep count, form meter and the current fault."""
    s = min(frame.shape[:2]) / 720  # scale text with the video resolution

    def px(v):
        return int(v * s)

    def text(msg, y, size, color, thick=2):
        cv2.putText(frame, msg, (px(16), px(y)), FONT, size * s, color,
                    max(1, px(thick)), cv2.LINE_AA)

    cv2.rectangle(frame, (0, 0), (px(380), px(200)), DARK, -1)
    text(f"PUSH-UPS: {exercise.reps}", 36, 0.9, WHITE)

    scored = result is not None and result.score is not None
    mark = "~" if scored and result.estimated else ""
    text(f"FORM {mark}{percent:.0f}%" if scored else "FORM --", 80, 1.1,
         meter_color(percent) if scored else GREY, 3)
    x0, x1, y0, y1 = px(16), px(360), px(96), px(120)
    if scored:
        fill = x0 + int((x1 - x0) * percent / 100)
        cv2.rectangle(frame, (x0, y0), (fill, y1), meter_color(percent), -1)
    cv2.rectangle(frame, (x0, y0), (x1, y1), WHITE, max(1, px(2)))

    if result is None:
        text("no person detected", 152, 0.7, GREY)
    elif not result.in_position:
        text("not in push-up position", 152, 0.7, GREY)
    elif not scored:
        text("joints not visible", 152, 0.7, GREY)
    elif result.faults:
        text("FIX: " + ", ".join(result.faults), 152, 0.7, RED)
    else:
        text("body line OK" if percent >= 80 else "straighten body", 152, 0.7,
             meter_color(percent))
    if scored and result.estimated:
        text("~ estimate: legs off-screen", 186, 0.6, YELLOW, 1)


def process(path: Path, out_dir: Path, model: str) -> None:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    out_path = out_dir / f"{path.stem}_scored.mp4"

    backend = make_backend("mediapipe", variant=model)  # fresh tracker per video
    exercise = PushUp()
    smooth = EMA(alpha=0.3)  # stops the meter flickering
    writer = None
    scores: list[float] = []
    frames = estimated = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames += 1
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, (w, h))
                if not writer.isOpened():
                    raise SystemExit(f"cannot write {out_path}")

            pose = backend.infer(frame)
            result = exercise.update(pose) if pose else None
            percent = 0.0
            if result and result.score is not None:
                scores.append(result.score)
                estimated += result.estimated
                percent = smooth.update(result.score)
            else:
                smooth.reset()

            if pose and result:
                draw_pose(frame, pose, result)
            draw_panel(frame, exercise, result, percent)
            writer.write(frame)
    finally:
        cap.release()
        backend.close()
        if writer is not None:
            writer.release()

    average = f"{sum(scores) / len(scores):.0f}%" if scores else "n/a"
    print(f"\n[{path.name}]\n  reps {exercise.reps} (no fault: {exercise.good_reps}) | "
          f"average form {average} | scored {len(scores)}/{frames} frames "
          f"({estimated} estimated from off-screen legs)\n  saved {out_path}")


def main(argv=None):
    p = argparse.ArgumentParser(description="Score push-up form in video files")
    p.add_argument("videos", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=Path("output"))
    p.add_argument("--model", choices=("lite", "full", "heavy"), default="lite")
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for path in args.videos:
        process(path, args.out, args.model)


if __name__ == "__main__":
    main()
