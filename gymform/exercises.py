"""Exercise definitions: rep counting state machine + form rules.

Rep counting uses two thresholds (hysteresis) on one "primary" joint angle:

    angle > up_thresh    -> state UP   (start / finish position)
    angle < down_thresh  -> state DOWN (bottom of the rep)

A rep is counted on the transition DOWN -> UP. Because the two thresholds are
far apart, jitter around a single value cannot produce fake reps. If the user
leaves UP but comes back without ever reaching DOWN, it is a "half rep" and is
not counted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .geometry import EMA, angle_from_vertical, joint_angle
from .pose import Pose


# Body line (shoulder-hip-leg) angle mapped to a form percentage.
FULL_SCORE_ANGLE = 170.0   # this straight or straighter = 100 %
ZERO_SCORE_ANGLE = 140.0   # this bent or worse = 0 %
MAX_PLANK_TILT = 45.0      # torso steeper than this (degrees from floor) = not a push-up


def form_score(body_angle: float) -> float:
    """Linear 0..100 score between ZERO_SCORE_ANGLE and FULL_SCORE_ANGLE."""
    ratio = (body_angle - ZERO_SCORE_ANGLE) / (FULL_SCORE_ANGLE - ZERO_SCORE_ANGLE)
    return 100.0 * min(1.0, max(0.0, ratio))


@dataclass
class FrameResult:
    angle: float | None = None          # smoothed primary angle
    state: str = "UP"
    faults: list[str] = field(default_factory=list)  # live form faults this frame
    message: str = ""                    # last event, e.g. "Rep 5 - good"
    tracking: bool = True                # False when key joints are not visible
    joints_used: tuple[str, ...] = ()    # joints to highlight in the overlay
    in_position: bool = True             # False when not in the exercise position
    score: float | None = None           # live form percentage, None = not scored
    estimated: bool = False              # score relies on a joint outside the image


class Exercise:
    name = "base"
    up_thresh = 160.0
    down_thresh = 90.0
    hint = ""

    def __init__(self) -> None:
        self.reps = 0
        self.good_reps = 0
        self.state = "UP"
        self._ema = EMA(alpha=0.5)
        self._in_rep = False
        self._min_angle = 180.0
        self._rep_faults: set[str] = set()
        self._message = ""
        self.last_rep_faults: list[str] = []

    # --- to be provided by each exercise -------------------------------------
    def primary_joints(self, side: str) -> tuple[str, str, str]:
        raise NotImplementedError

    def check_form(self, pose: Pose, side: str, angle: float) -> list[str]:
        return []

    def in_position(self, pose: Pose, side: str) -> bool:
        return True

    def score(self, pose: Pose, side: str) -> float | None:
        return None

    def is_estimated(self, pose: Pose, side: str) -> bool:
        return False

    # --- shared logic ---------------------------------------------------------
    def update(self, pose: Pose) -> FrameResult:
        side = pose.best_side()
        a, b, c = self.primary_joints(side)
        ka, kb, kc = pose.get(a), pose.get(b), pose.get(c)
        if not (ka and kb and kc):
            return FrameResult(state=self.state, tracking=False, message=self._message)

        if not self.in_position(pose, side):
            self._abandon_rep()
            return FrameResult(state=self.state, in_position=False, message=self._message)

        angle = self._ema.update(joint_angle(ka, kb, kc))
        faults = self.check_form(pose, side, angle)
        self.step(angle, faults)
        return FrameResult(
            angle=angle,
            state=self.state,
            faults=faults,
            message=self._message,
            joints_used=(a, b, c),
            score=self.score(pose, side),
            estimated=self.is_estimated(pose, side),
        )

    def step(self, angle: float, faults: list[str]) -> None:
        """Advance the state machine with one (already smoothed) angle sample."""
        if self.state == "UP" and angle < self.up_thresh - 15:
            # left the top position: a rep attempt has started
            if not self._in_rep:
                self._in_rep = True
                self._min_angle = angle
                self._rep_faults = set()

        if self._in_rep:
            self._min_angle = min(self._min_angle, angle)
            self._rep_faults.update(faults)

        if self.state == "UP" and angle < self.down_thresh:
            self.state = "DOWN"
        elif self.state == "DOWN" and angle > self.up_thresh:
            self.state = "UP"
            self._finish_rep(counted=True)
        elif self.state == "UP" and self._in_rep and angle > self.up_thresh:
            # came back up without reaching the bottom
            self._finish_rep(counted=False)

    def _abandon_rep(self) -> None:
        self.state = "UP"
        self._in_rep = False
        self._ema.reset()

    def _finish_rep(self, counted: bool) -> None:
        self._in_rep = False
        if not counted:
            self._message = "Half rep - go deeper!"
            self.last_rep_faults = ["not full range"]
            return
        self.reps += 1
        self.last_rep_faults = sorted(self._rep_faults)
        if self.last_rep_faults:
            self._message = f"Rep {self.reps} - fix: {', '.join(self.last_rep_faults)}"
        else:
            self.good_reps += 1
            self._message = f"Rep {self.reps} - good form"

    def reset(self) -> None:
        self.__init__()


class PushUp(Exercise):
    """Side view. Primary angle = elbow (shoulder-elbow-wrist)."""

    name = "pushup"
    up_thresh = 155.0
    down_thresh = 90.0
    hint = "Side-on, whole body in frame"

    def primary_joints(self, side):
        return (f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist")

    def in_position(self, pose, side):
        shoulder = pose.get(f"{side}_shoulder")
        hip = pose.get(f"{side}_hip")
        if not (shoulder and hip):
            return True  # cannot tell, so do not reject
        lean = angle_from_vertical(shoulder, hip)  # 90 = torso level with the floor
        return abs(lean - 90) <= MAX_PLANK_TILT

    def body_line(self, pose, side):
        """(shoulder, hip, leg) keypoints.

        Leg preference: visible ankle, visible knee, then the model's estimate of
        an off-screen ankle or knee (see is_estimated).
        """
        shoulder = pose.get(f"{side}_shoulder")
        hip = pose.get(f"{side}_hip")
        ankle, knee = f"{side}_ankle", f"{side}_knee"
        leg = (pose.get_in_frame(ankle) or pose.get_in_frame(knee)
               or pose.get(ankle) or pose.get(knee))
        return (shoulder, hip, leg) if shoulder and hip and leg else None

    def is_estimated(self, pose, side):
        visible = any(pose.get_in_frame(f"{side}_{j}") for j in ("ankle", "knee"))
        return not visible and self.body_line(pose, side) is not None

    def score(self, pose, side):
        line = self.body_line(pose, side)
        return form_score(joint_angle(*line)) if line else None

    def check_form(self, pose, side, angle):
        faults: list[str] = []
        line = self.body_line(pose, side)
        if line:
            shoulder, hip, leg = line
            if joint_angle(shoulder, hip, leg) < 160:
                # hip above the shoulder-leg line => piking, below => sagging
                t = (hip.x - shoulder.x) / ((leg.x - shoulder.x) or 1e-6)
                line_y = shoulder.y + t * (leg.y - shoulder.y)
                faults.append("hips too high" if hip.y < line_y else "hips sagging")
        return faults


class BicepCurl(Exercise):
    """Side view. Primary angle = elbow. Rest = arm extended, bottom = fully curled."""

    name = "curl"
    up_thresh = 150.0   # arm extended
    down_thresh = 55.0  # fully contracted
    hint = "Side-on, keep elbow by your side"

    def primary_joints(self, side):
        return (f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist")

    def check_form(self, pose, side, angle):
        shoulder = pose.get(f"{side}_shoulder")
        elbow = pose.get(f"{side}_elbow")
        hip = pose.get(f"{side}_hip")
        faults: list[str] = []
        if shoulder and elbow and hip:
            # upper arm should stay roughly parallel to the torso
            if joint_angle(hip, shoulder, elbow) > 30:
                faults.append("elbow drifting")
            if angle_from_vertical(shoulder, hip) > 15:
                faults.append("don't swing torso")
        return faults


EXERCISES: dict[str, type[Exercise]] = {
    cls.name: cls for cls in (PushUp, BicepCurl)
}
