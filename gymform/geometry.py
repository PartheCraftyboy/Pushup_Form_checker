"""Joint-angle math."""

from __future__ import annotations

import math

from .pose import Keypoint


def joint_angle(a: Keypoint, b: Keypoint, c: Keypoint) -> float:
    """Angle ABC in degrees (0..180) at vertex b, e.g. hip-knee-ankle = knee angle."""
    v1 = (a.x - b.x, a.y - b.y)
    v2 = (c.x - b.x, c.y - b.y)
    n1 = math.hypot(*v1)
    n2 = math.hypot(*v2)
    if n1 == 0 or n2 == 0:
        return 0.0
    cos = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def angle_from_vertical(top: Keypoint, bottom: Keypoint) -> float:
    """Lean of the segment bottom->top from vertical, in degrees (0 = upright).

    Image y grows downward, so "up" is -y.
    """
    dx = top.x - bottom.x
    dy = bottom.y - top.y
    if dx == 0 and dy == 0:
        return 0.0
    return abs(math.degrees(math.atan2(dx, dy)))


class EMA:
    """Exponential moving average to stop angle jitter from causing false reps."""

    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha
        self.value: float | None = None

    def update(self, x: float) -> float:
        self.value = x if self.value is None else self.alpha * x + (1 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None
