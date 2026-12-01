"""Draw skeleton, joint markers and the HUD on a frame."""

from __future__ import annotations

import cv2
import numpy as np

from .exercises import Exercise, FrameResult
from .pose import SKELETON, Pose

GREEN = (80, 220, 100)
RED = (60, 60, 235)
YELLOW = (0, 210, 255)
WHITE = (255, 255, 255)
GREY = (160, 160, 160)
DARK = (25, 25, 25)


def _pt(kp):
    return int(kp.x), int(kp.y)


def draw_pose(frame: np.ndarray, pose: Pose, result: FrameResult) -> None:
    color = RED if result.faults else GREEN
    for a, b in SKELETON:
        ka, kb = pose.get(a), pose.get(b)
        if ka and kb:
            cv2.line(frame, _pt(ka), _pt(kb), GREY, 2, cv2.LINE_AA)
    # highlight the limb used for counting
    used = [pose.get(n) for n in result.joints_used]
    if all(used) and len(used) == 3:
        cv2.line(frame, _pt(used[0]), _pt(used[1]), color, 4, cv2.LINE_AA)
        cv2.line(frame, _pt(used[1]), _pt(used[2]), color, 4, cv2.LINE_AA)
    for name in pose.keypoints:
        kp = pose.get(name)
        if kp:
            r = 7 if name in result.joints_used else 4
            cv2.circle(frame, _pt(kp), r, color if name in result.joints_used else WHITE, -1, cv2.LINE_AA)
    if result.angle is not None and len(used) == 3 and used[1]:
        x, y = _pt(used[1])
        cv2.putText(frame, f"{result.angle:.0f} deg", (x + 12, y - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, YELLOW, 2, cv2.LINE_AA)


def draw_hud(frame: np.ndarray, ex: Exercise, result: FrameResult | None,
             fps: float, infer_ms: float, backend: str) -> None:
    h, w = frame.shape[:2]
    # left panel: counters
    cv2.rectangle(frame, (0, 0), (260, 150), DARK, -1)
    cv2.putText(frame, ex.name.upper(), (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, YELLOW, 2, cv2.LINE_AA)
    cv2.putText(frame, f"REPS {ex.reps}", (12, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.3, WHITE, 3, cv2.LINE_AA)
    cv2.putText(frame, f"good {ex.good_reps}  bad {ex.reps - ex.good_reps}", (12, 105),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREY, 1, cv2.LINE_AA)
    state = result.state if result else "-"
    cv2.putText(frame, f"stage: {state}", (12, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREY, 1, cv2.LINE_AA)

    # right corner: performance (useful for the 5W vs 10W benchmark)
    perf = f"{backend}  {fps:4.1f} fps  {infer_ms:4.0f} ms"
    (tw, _), _ = cv2.getTextSize(perf, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(frame, (w - tw - 20, 0), (w, 28), DARK, -1)
    cv2.putText(frame, perf, (w - tw - 10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, WHITE, 1, cv2.LINE_AA)

    # bottom banner: live faults / last event / hint
    if result is not None and not result.in_position:
        text, col = f"Get into position - {ex.hint}", YELLOW
    elif result is None or not result.tracking:
        text, col = f"Move into frame - {ex.hint}", YELLOW
    elif result.faults:
        text, col = "FIX: " + ", ".join(result.faults), RED
    else:
        text, col = result.message or ex.hint, GREEN
    cv2.rectangle(frame, (0, h - 40), (w, h), DARK, -1)
    cv2.putText(frame, text, (12, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)
