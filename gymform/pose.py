"""Backend-independent pose representation.

Every pose backend (MediaPipe on a PC, jetson-inference posenet on the Nano)
converts its own output into this common format, so the rest of the
pipeline (angles, rep counting, form rules, drawing) never changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# The joints we care about. Both MediaPipe (33 pts) and posenet resnet18-body
# (18 pts) provide all of these.
JOINTS = (
    "nose",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
)

# Skeleton edges used for drawing.
SKELETON = (
    ("left_shoulder", "right_shoulder"),
    ("left_hip", "right_hip"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
    ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
)


@dataclass(frozen=True)
class Keypoint:
    x: float  # pixel coordinates
    y: float
    score: float  # 0..1 visibility / confidence


@dataclass
class Pose:
    keypoints: dict[str, Keypoint] = field(default_factory=dict)
    size: tuple[int, int] | None = None  # (width, height) of the source frame

    def get(self, name: str, min_score: float = 0.5) -> Keypoint | None:
        kp = self.keypoints.get(name)
        return kp if kp is not None and kp.score >= min_score else None

    def get_in_frame(self, name: str) -> Keypoint | None:
        """Like get(), but also rejects points the model placed outside the image."""
        kp = self.get(name)
        if kp is None or self.size is None:
            return kp
        w, h = self.size
        return kp if 0 <= kp.x < w and 0 <= kp.y < h else None

    def side_score(self, side: str) -> float:
        """Average confidence of one body side — used to pick the side facing the camera."""
        names = [f"{side}_{j}" for j in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")]
        scores = [self.keypoints[n].score for n in names if n in self.keypoints]
        return sum(scores) / len(scores) if scores else 0.0

    def best_side(self) -> str:
        return "left" if self.side_score("left") >= self.side_score("right") else "right"
