from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

MODELS_DIR = Path(__file__).resolve().parent / "models"
DEFAULT_FACE_MODEL = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
DEFAULT_EMOTION_MODEL = MODELS_DIR / "enet_b0_8_best_vgaf.onnx"

# AffectNet 8-class order for EmotiEffLib / HSEmotion models
HSE_EMOTIONS: tuple[str, ...] = (
    "Anger",
    "Contempt",
    "Disgust",
    "Fear",
    "Happiness",
    "Neutral",
    "Sadness",
    "Surprise",
)

# Unified display order for calm, non-jumping UI bars
DISPLAY_ORDER: tuple[str, ...] = (
    "Happiness",
    "Neutral",
    "Surprise",
    "Sadness",
    "Anger",
    "Fear",
    "Disgust",
    "Contempt",
)

EMOTION_COLORS: dict[str, str] = {
    "Happiness": "#34D399",  # soft emerald
    "Neutral": "#94A3B8",    # cool slate
    "Surprise": "#FBBF24",   # warm amber
    "Sadness": "#60A5FA",    # calm blue
    "Anger": "#F87171",      # muted coral red
    "Fear": "#A78BFA",       # soft violet
    "Disgust": "#A3E635",    # sage lime
    "Contempt": "#FB923C",   # muted orange
}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class DetectionResult:
    bbox: tuple[int, int, int, int] | None = None
    face_confidence: float = 0.0
    emotion: str = "No face"
    confidence: float = 0.0
    scores: dict[str, float] = field(
        default_factory=lambda: {label: 0.0 for label in DISPLAY_ORDER}
    )
    inference_ms: float = 0.0


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def _hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    hex_color = hex_color.lstrip("#")
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return (b, g, r)


class MoodDetector:
    """Real-time face and mood detector powered by OpenCV DNN."""

    def __init__(
        self,
        face_model_path: Path = DEFAULT_FACE_MODEL,
        emotion_model_path: Path = DEFAULT_EMOTION_MODEL,
        score_threshold: float = 0.72,
        smoothing_alpha: float = 0.28,
        max_missed_frames: int = 12,
    ) -> None:
        if not Path(face_model_path).exists():
            raise FileNotFoundError(f"Face model not found: {face_model_path}")
        if not Path(emotion_model_path).exists():
            raise FileNotFoundError(f"Emotion model not found: {emotion_model_path}")

        self.face_model_path = Path(face_model_path)
        self.emotion_model_path = Path(emotion_model_path)
        self.smoothing_alpha = float(np.clip(smoothing_alpha, 0.05, 1.0))
        self.max_missed_frames = max_missed_frames

        self._input_size: tuple[int, int] = (640, 480)
        self._face_detector = cv2.FaceDetectorYN.create(
            str(self.face_model_path),
            "",
            self._input_size,
            score_threshold=score_threshold,
            nms_threshold=0.3,
            top_k=5000,
        )
        self._emotion_net = cv2.dnn.readNetFromONNX(str(self.emotion_model_path))

        self._labels = HSE_EMOTIONS
        self._smoothed_probs: np.ndarray | None = None
        self._missed_frames = 0

    @property
    def model_display_name(self) -> str:
        return "EfficientNet-B0 · AffectNet"

    def reset_smoothing(self) -> None:
        self._smoothed_probs = None
        self._missed_frames = 0

    def _detect_primary_face(
        self, frame_bgr: np.ndarray
    ) -> tuple[tuple[int, int, int, int], float] | None:
        h, w = frame_bgr.shape[:2]

        # Run YuNet at max width 640 for speed, then map bbox back to full resolution
        if w > 640:
            scale = 640.0 / w
            det_w = 640
            det_h = max(1, int(round(h * scale)))
            det_frame = cv2.resize(frame_bgr, (det_w, det_h), interpolation=cv2.INTER_LINEAR)
        else:
            scale = 1.0
            det_w, det_h = w, h
            det_frame = frame_bgr

        if (det_w, det_h) != self._input_size:
            self._face_detector.setInputSize((det_w, det_h))
            self._input_size = (det_w, det_h)

        _, faces = self._face_detector.detect(det_frame)
        if faces is None or len(faces) == 0:
            return None

        # Choose the largest detected face (most likely the active user)
        best = max(faces, key=lambda f: float(f[2] * f[3]))
        inv_scale = 1.0 / scale
        x = int(round(float(best[0]) * inv_scale))
        y = int(round(float(best[1]) * inv_scale))
        bw = int(round(float(best[2]) * inv_scale))
        bh = int(round(float(best[3]) * inv_scale))
        conf = float(best[14])

        x = max(0, x)
        y = max(0, y)
        bw = min(bw, w - x)
        bh = min(bh, h - y)
        if bw < 20 or bh < 20:
            return None

        return (x, y, bw, bh), conf

    def _crop_face(
        self, frame_bgr: np.ndarray, bbox: tuple[int, int, int, int]
    ) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        x, y, bw, bh = bbox

        # Slight margin captures brows and chin cleanly for AffectNet models
        pad_x = int(bw * 0.08)
        pad_y = int(bh * 0.08)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + bw + pad_x)
        y2 = min(h, y + bh + pad_y)
        return frame_bgr[y1:y2, x1:x2]

    def _preprocess_face(self, face_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
        x = resized.astype(np.float32) / 255.0
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        return np.transpose(x, (2, 0, 1))[np.newaxis, ...].astype(np.float32)

    def analyze(self, frame_bgr: np.ndarray) -> DetectionResult:
        t0 = time.perf_counter()
        detected = self._detect_primary_face(frame_bgr)

        if detected is None:
            self._missed_frames += 1
            if self._missed_frames > self.max_missed_frames:
                self._smoothed_probs = None
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return DetectionResult(inference_ms=elapsed_ms)

        self._missed_frames = 0
        bbox, face_conf = detected
        face_crop = self._crop_face(frame_bgr, bbox)
        if face_crop.size == 0:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return DetectionResult(inference_ms=elapsed_ms)

        blob = self._preprocess_face(face_crop)
        self._emotion_net.setInput(blob)
        logits = self._emotion_net.forward()[0].astype(np.float32)
        probs = _softmax(logits)

        if self._smoothed_probs is None:
            self._smoothed_probs = probs
        else:
            a = self.smoothing_alpha
            self._smoothed_probs = a * probs + (1.0 - a) * self._smoothed_probs

        raw_scores = {
            label: float(self._smoothed_probs[idx])
            for idx, label in enumerate(self._labels)
        }
        ordered_scores = {label: raw_scores.get(label, 0.0) for label in DISPLAY_ORDER}
        top_emotion = max(ordered_scores, key=ordered_scores.get)
        top_conf = ordered_scores[top_emotion]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return DetectionResult(
            bbox=bbox,
            face_confidence=face_conf,
            emotion=top_emotion,
            confidence=top_conf,
            scores=ordered_scores,
            inference_ms=elapsed_ms,
        )


def draw_minimal_overlay(frame_bgr: np.ndarray, result: DetectionResult) -> np.ndarray:
    """Draw a subtle corner-bracket frame around the detected face."""
    if result.bbox is None:
        return frame_bgr

    out = frame_bgr.copy()
    x, y, w, h = result.bbox
    color = _hex_to_bgr(EMOTION_COLORS.get(result.emotion, "#94A3B8"))
    corner = max(14, min(28, int(min(w, h) * 0.16)))
    thickness = 2

    # Top-left
    cv2.line(out, (x, y), (x + corner, y), color, thickness, cv2.LINE_AA)
    cv2.line(out, (x, y), (x, y + corner), color, thickness, cv2.LINE_AA)
    # Top-right
    cv2.line(out, (x + w, y), (x + w - corner, y), color, thickness, cv2.LINE_AA)
    cv2.line(out, (x + w, y), (x + w, y + corner), color, thickness, cv2.LINE_AA)
    # Bottom-left
    cv2.line(out, (x, y + h), (x + corner, y + h), color, thickness, cv2.LINE_AA)
    cv2.line(out, (x, y + h), (x, y + h - corner), color, thickness, cv2.LINE_AA)
    # Bottom-right
    cv2.line(out, (x + w, y + h), (x + w - corner, y + h), color, thickness, cv2.LINE_AA)
    cv2.line(out, (x + w, y + h), (x + w, y + h - corner), color, thickness, cv2.LINE_AA)

    return out
