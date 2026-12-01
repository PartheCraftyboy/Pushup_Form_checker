"""Pose-estimation backends. Each one turns a BGR frame into a common `Pose`.

- MediaPipeBackend : laptop / PC development (CPU, BlazePose).
- JetsonPoseNetBackend : Jetson Nano, jetson-inference poseNet (resnet18-body,
  TensorRT-optimised, bottom-up CMAP + PAF model from the syllabus).
"""

from __future__ import annotations

import os
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from .pose import JOINTS, Keypoint, Pose

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# MediaPipe BlazePose landmark indices for the joints we use.
_MP_INDEX = {
    "nose": 0,
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28,
}

_MP_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_{v}/float16/latest/pose_landmarker_{v}.task"
)


class PoseBackend:
    name = "base"

    def infer(self, frame_bgr: np.ndarray) -> Pose | None:
        raise NotImplementedError

    def close(self) -> None:
        pass


class MediaPipeBackend(PoseBackend):
    name = "mediapipe"

    def __init__(self, variant: str = "lite"):
        os.environ.setdefault("GLOG_minloglevel", "2")  # hide noisy runtime INFO/WARNING logs
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import mediapipe as mp
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision

        self._mp = mp
        model_path = self._ensure_model(variant)
        options = vision.PoseLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._t0 = time.monotonic()
        self._last_ts = -1

    @staticmethod
    def _ensure_model(variant: str) -> Path:
        MODELS_DIR.mkdir(exist_ok=True)
        path = MODELS_DIR / f"pose_landmarker_{variant}.task"
        if path.exists() and not zipfile.is_zipfile(path):
            print(f"[backend] {path.name} is corrupt (partial download?) - re-downloading")
            path.unlink()
        if not path.exists():
            print(f"[backend] downloading MediaPipe pose model ({variant}) ...")
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(_MP_MODEL_URL.format(v=variant), tmp)
            if not zipfile.is_zipfile(tmp):  # .task files are zip bundles
                tmp.unlink()
                raise RuntimeError(f"downloaded {variant} model is not a valid .task file")
            tmp.replace(path)  # atomic: never leaves a half-written model behind
        return path

    def infer(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        ts = int((time.monotonic() - self._t0) * 1000)
        ts = max(ts, self._last_ts + 1)  # VIDEO mode needs strictly increasing timestamps
        self._last_ts = ts
        result = self._landmarker.detect_for_video(image, ts)
        if not result.pose_landmarks:
            return None
        lms = result.pose_landmarks[0]
        kps = {
            name: Keypoint(lms[i].x * w, lms[i].y * h, float(lms[i].visibility or 0.0))
            for name, i in _MP_INDEX.items()
        }
        return Pose(kps, size=(w, h))

    def close(self):
        self._landmarker.close()


class JetsonPoseNetBackend(PoseBackend):
    """Runs on the Jetson Nano inside the dustynv/jetson-inference container."""

    name = "posenet"

    def __init__(self, network: str = "resnet18-body", threshold: float = 0.15):
        from jetson_inference import poseNet  # type: ignore
        from jetson_utils import cudaFromNumpy  # type: ignore

        self._net = poseNet(network, threshold=threshold)
        self._to_cuda = cudaFromNumpy

    def infer(self, frame_bgr):
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        poses = self._net.Process(self._to_cuda(rgb), overlay="none")
        if not poses:
            return None
        # largest person = the one exercising closest to the camera
        best = max(poses, key=lambda p: (p.Right - p.Left) * (p.Bottom - p.Top))
        kps = {}
        for kp in best.Keypoints:
            name = self._net.GetKeypointName(kp.ID)
            if name in JOINTS:
                # posenet only returns keypoints above threshold -> treat as confident
                kps[name] = Keypoint(float(kp.x), float(kp.y), 1.0)
        h, w = frame_bgr.shape[:2]
        return Pose(kps, size=(w, h))


def make_backend(name: str, **kwargs) -> PoseBackend:
    if name == "mediapipe":
        return MediaPipeBackend(**kwargs)
    if name == "posenet":
        return JetsonPoseNetBackend(**kwargs)
    raise ValueError(f"unknown backend {name!r}")
