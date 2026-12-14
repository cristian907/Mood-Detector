from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from detector import (
    DISPLAY_ORDER,
    EMOTION_COLORS,
    DetectionResult,
    MoodDetector,
    draw_minimal_overlay,
)


def probe_cameras(max_index: int = 4) -> list[int]:
    """Return available camera indices without noisy stderr probing."""
    cv_logging = getattr(getattr(cv2, "utils", None), "logging", None)
    prev_level = cv_logging.getLogLevel() if cv_logging else None
    if cv_logging is not None:
        cv_logging.setLogLevel(0)
    available: list[int] = []
    try:
        if sys.platform.startswith("linux"):
            candidates = sorted(
                int(p.name.removeprefix("video"))
                for p in Path("/dev").glob("video*")
                if p.name.removeprefix("video").isdigit()
            )
            backend = cv2.CAP_V4L2
        else:
            candidates = list(range(max_index))
            backend = cv2.CAP_ANY

        for idx in candidates:
            cap = cv2.VideoCapture(idx, backend)
            if cap.isOpened():
                ok, _ = cap.read()
                cap.release()
                if ok:
                    available.append(idx)
            else:
                cap.release()
    finally:
        if cv_logging is not None and prev_level is not None:
            cv_logging.setLogLevel(prev_level)
    return available or [0]


class CameraWorker(QtCore.QThread):
    """Captures frames at native camera FPS while running inference asynchronously."""

    frame_ready = QtCore.Signal(QtGui.QImage, object, float)
    error_occurred = QtCore.Signal(str)

    def __init__(
        self,
        detector: MoodDetector,
        camera_index: int = 0,
        parent: QtCore.QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._detector = detector
        self._camera_index = camera_index
        self._lock = threading.Lock()
        self._running = True
        self._pending_camera: int | None = None

        # Shared state between capture thread and async inference thread
        self._infer_event = threading.Event()
        self._latest_frame: np.ndarray | None = None
        self._latest_result: DetectionResult = DetectionResult()

    def switch_camera(self, camera_index: int) -> None:
        with self._lock:
            self._pending_camera = camera_index
            self._detector.reset_smoothing()

    def stop(self) -> None:
        with self._lock:
            self._running = False
        self._infer_event.set()

    def _open_capture(self, index: int) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index)
        if cap.isOpened():
            # Request MJPG to avoid low-FPS uncompressed YUYV throttling at HD
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_FPS, 30)
        return cap

    def _inference_loop(self) -> None:
        while True:
            self._infer_event.wait()
            self._infer_event.clear()

            with self._lock:
                if not self._running:
                    break
                frame = self._latest_frame
                self._latest_frame = None

            if frame is None:
                continue

            result = self._detector.analyze(frame)
            with self._lock:
                self._latest_result = result

    def run(self) -> None:
        cap = self._open_capture(self._camera_index)
        if not cap.isOpened():
            self.error_occurred.emit(
                f"Could not open camera {self._camera_index}. Check permissions or connection."
            )
            return

        infer_thread = threading.Thread(target=self._inference_loop, daemon=True)
        infer_thread.start()

        fps_ema = 0.0
        prev_time: float | None = None

        try:
            while True:
                with self._lock:
                    if not self._running:
                        break
                    new_cam = self._pending_camera
                    self._pending_camera = None

                if new_cam is not None and new_cam != self._camera_index:
                    cap.release()
                    self._camera_index = new_cam
                    cap = self._open_capture(self._camera_index)
                    prev_time = None
                    fps_ema = 0.0
                    if not cap.isOpened():
                        self.error_occurred.emit(
                            f"Could not open camera {self._camera_index}."
                        )
                        return

                ok, frame = cap.read()
                if not ok or frame is None:
                    self.msleep(10)
                    continue

                frame = cv2.flip(frame, 1)

                with self._lock:
                    self._latest_frame = frame
                    result = self._latest_result
                self._infer_event.set()

                annotated = draw_minimal_overlay(frame, result)
                rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                qimg = QtGui.QImage(
                    rgb.data, w, h, ch * w, QtGui.QImage.Format.Format_RGB888
                ).copy()

                now = time.perf_counter()
                if prev_time is not None:
                    dt = max(now - prev_time, 1e-4)
                    inst_fps = 1.0 / dt
                    fps_ema = (
                        inst_fps
                        if fps_ema == 0.0
                        else (0.2 * inst_fps + 0.8 * fps_ema)
                    )
                prev_time = now

                self.frame_ready.emit(qimg, result, fps_ema)
        finally:
            with self._lock:
                self._running = False
            self._infer_event.set()
            infer_thread.join(timeout=1.0)
            cap.release()


class VideoCanvas(QtWidgets.QWidget):
    """Minimalist rounded video preview surface with subtle status pill."""

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._image: QtGui.QImage | None = None
        self._status_text: str = "Starting camera..."
        self._pill_text: str = ""
        self._is_live: bool = False
        self.setMinimumSize(480, 340)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Expanding,
        )

    def set_frame(self, image: QtGui.QImage, fps: float) -> None:
        self._image = image
        self._is_live = True
        self._pill_text = f"LIVE  ·  {fps:.0f} fps"
        self.update()

    def set_message(self, text: str) -> None:
        self._image = None
        self._is_live = False
        self._pill_text = ""
        self._status_text = text
        self.update()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QtGui.QPainter.RenderHint.SmoothPixmapTransform, True)

        rect = QtCore.QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        radius = 16.0

        clip_path = QtGui.QPainterPath()
        clip_path.addRoundedRect(rect, radius, radius)
        painter.save()
        painter.setClipPath(clip_path)

        painter.fillRect(rect, QtGui.QColor("#11141A"))

        if self._image is not None:
            img_size = self._image.size()
            scaled = img_size.scaled(
                int(rect.width()),
                int(rect.height()),
                QtCore.Qt.AspectRatioMode.KeepAspectRatio,
            )
            x = rect.x() + (rect.width() - scaled.width()) / 2.0
            y = rect.y() + (rect.height() - scaled.height()) / 2.0
            target = QtCore.QRectF(x, y, scaled.width(), scaled.height())
            painter.drawImage(target, self._image)
        else:
            painter.setPen(QtGui.QColor("#7C8496"))
            font = painter.font()
            font.setPointSize(11)
            painter.setFont(font)
            painter.drawText(
                rect.adjusted(24, 24, -24, -24),
                QtCore.Qt.AlignmentFlag.AlignCenter | QtCore.Qt.TextFlag.TextWordWrap,
                self._status_text,
            )

        if self._pill_text:
            pill_font = QtGui.QFont(painter.font())
            pill_font.setPointSize(8)
            pill_font.setWeight(QtGui.QFont.Weight.DemiBold)
            painter.setFont(pill_font)
            fm = QtGui.QFontMetrics(pill_font)
            text_w = fm.horizontalAdvance(self._pill_text)
            pill_w = text_w + 32
            pill_h = 26
            pill_rect = QtCore.QRectF(rect.x() + 14, rect.y() + 14, pill_w, pill_h)

            painter.setBrush(QtGui.QColor(14, 16, 20, 185))
            painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 22), 1.0))
            painter.drawRoundedRect(pill_rect, 13.0, 13.0)

            dot_color = QtGui.QColor("#34D399" if self._is_live else "#F87171")
            painter.setBrush(dot_color)
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.drawEllipse(
                QtCore.QPointF(pill_rect.x() + 13, pill_rect.center().y()), 3.5, 3.5
            )

            painter.setPen(QtGui.QColor("#E5E7EB"))
            painter.drawText(
                pill_rect.adjusted(22, 0, -8, 0),
                QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.AlignmentFlag.AlignLeft,
                self._pill_text,
            )

        painter.restore()

        painter.setPen(QtGui.QPen(QtGui.QColor("#232834"), 1.0))
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(rect, radius, radius)


class EmotionBarRow(QtWidgets.QWidget):
    """Single ultra-clean emotion probability bar."""

    def __init__(
        self, label: str, accent_hex: str, parent: QtWidgets.QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._label = label
        self._accent = QtGui.QColor(accent_hex)
        self._value = 0.0
        self._active = False
        self.setFixedHeight(28)

    def set_score(self, value: float, active: bool) -> None:
        clamped = max(0.0, min(1.0, value))
        if abs(clamped - self._value) < 0.002 and active == self._active:
            return
        self._value = clamped
        self._active = active
        self.update()

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)

        w = self.width()
        label_font = QtGui.QFont(painter.font())
        label_font.setPointSize(9)
        label_font.setWeight(
            QtGui.QFont.Weight.DemiBold if self._active else QtGui.QFont.Weight.Normal
        )
        painter.setFont(label_font)

        text_color = QtGui.QColor("#F3F4F6") if self._active else QtGui.QColor("#8E96A8")
        painter.setPen(text_color)
        painter.drawText(
            QtCore.QRectF(0, 0, w - 42, 18),
            QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.AlignmentFlag.AlignLeft,
            self._label,
        )

        pct_color = QtGui.QColor("#E5E7EB") if self._active else QtGui.QColor("#6B7280")
        painter.setPen(pct_color)
        painter.drawText(
            QtCore.QRectF(w - 42, 0, 42, 18),
            QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.AlignmentFlag.AlignRight,
            f"{self._value * 100:0.0f}%",
        )

        track = QtCore.QRectF(0, 22, w, 4.0)
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(QtGui.QColor("#1F2430"))
        painter.drawRoundedRect(track, 2.0, 2.0)

        fill_w = max(0.0, w * self._value)
        if fill_w > 1.5:
            bar_color = QtGui.QColor(self._accent)
            if not self._active:
                bar_color.setAlpha(135)
            painter.setBrush(bar_color)
            painter.drawRoundedRect(QtCore.QRectF(0, 22, fill_w, 4.0), 2.0, 2.0)


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, camera_index: int = 0) -> None:
        super().__init__()
        self.setWindowTitle("Mood")
        self.resize(980, 560)
        self.setMinimumSize(820, 480)

        self._detector = MoodDetector()
        self._cameras = probe_cameras()
        if camera_index not in self._cameras:
            self._cameras.insert(0, camera_index)

        self._build_ui(camera_index)
        self._apply_styles()

        self._worker = CameraWorker(self._detector, camera_index=camera_index, parent=self)
        self._worker.frame_ready.connect(self._on_frame)
        self._worker.error_occurred.connect(self._on_error)
        self._worker.start()

        QtGui.QShortcut(QtGui.QKeySequence("Escape"), self, self.close)
        QtGui.QShortcut(QtGui.QKeySequence("Q"), self, self.close)

    def _build_ui(self, initial_camera: int) -> None:
        root = QtWidgets.QWidget()
        self.setCentralWidget(root)

        outer = QtWidgets.QHBoxLayout(root)
        outer.setContentsMargins(20, 20, 20, 20)
        outer.setSpacing(20)

        # Left: live webcam canvas
        self._canvas = VideoCanvas()
        outer.addWidget(self._canvas, stretch=3)

        # Right: minimalist telemetry panel
        panel = QtWidgets.QFrame()
        panel.setObjectName("sidePanel")
        panel.setFixedWidth(296)
        panel_layout = QtWidgets.QVBoxLayout(panel)
        panel_layout.setContentsMargins(22, 22, 22, 20)
        panel_layout.setSpacing(14)

        kicker = QtWidgets.QLabel("CURRENT MOOD")
        kicker.setObjectName("kicker")
        panel_layout.addWidget(kicker)

        mood_header = QtWidgets.QHBoxLayout()
        mood_header.setSpacing(10)
        mood_header.setContentsMargins(0, 0, 0, 0)

        self._mood_dot = QtWidgets.QLabel()
        self._mood_dot.setFixedSize(10, 10)
        self._set_dot_color("#4B5563")
        mood_header.addWidget(self._mood_dot, alignment=QtCore.Qt.AlignmentFlag.AlignVCenter)

        self._mood_label = QtWidgets.QLabel("Waiting...")
        self._mood_label.setObjectName("moodTitle")
        mood_header.addWidget(self._mood_label, stretch=1)

        self._conf_label = QtWidgets.QLabel("--")
        self._conf_label.setObjectName("moodConf")
        mood_header.addWidget(self._conf_label)

        panel_layout.addLayout(mood_header)

        divider = QtWidgets.QFrame()
        divider.setObjectName("divider")
        divider.setFixedHeight(1)
        panel_layout.addWidget(divider)

        bars_container = QtWidgets.QVBoxLayout()
        bars_container.setSpacing(10)
        self._bars: dict[str, EmotionBarRow] = {}
        for emotion in DISPLAY_ORDER:
            row = EmotionBarRow(emotion, EMOTION_COLORS[emotion])
            self._bars[emotion] = row
            bars_container.addWidget(row)
        panel_layout.addLayout(bars_container)

        panel_layout.addStretch(1)

        # Camera switcher (only shown when >1 working camera exists)
        if len(self._cameras) > 1:
            cam_row = QtWidgets.QHBoxLayout()
            cam_row.setSpacing(8)
            cam_lbl = QtWidgets.QLabel("Camera")
            cam_lbl.setObjectName("metaLabel")
            cam_row.addWidget(cam_lbl)

            self._cam_combo = QtWidgets.QComboBox()
            for idx in self._cameras:
                self._cam_combo.addItem(f"Camera {idx}", idx)
            self._cam_combo.setCurrentIndex(self._cameras.index(initial_camera))
            self._cam_combo.currentIndexChanged.connect(self._on_camera_changed)
            cam_row.addWidget(self._cam_combo, stretch=1)
            panel_layout.addLayout(cam_row)

        footer = QtWidgets.QHBoxLayout()
        footer.setContentsMargins(0, 4, 0, 0)

        model_lbl = QtWidgets.QLabel(self._detector.model_display_name)
        model_lbl.setObjectName("footerLabel")
        footer.addWidget(model_lbl)
        footer.addStretch(1)

        self._latency_lbl = QtWidgets.QLabel("-- ms")
        self._latency_lbl.setObjectName("footerLabel")
        footer.addWidget(self._latency_lbl)

        panel_layout.addLayout(footer)
        outer.addWidget(panel)

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background-color: #0B0D11;
                color: #F3F4F6;
                font-family: "Inter", "Cantarell", "Segoe UI", "DejaVu Sans", sans-serif;
            }
            QFrame#sidePanel {
                background-color: #12151C;
                border: 1px solid #232834;
                border-radius: 16px;
            }
            QFrame#sidePanel QWidget {
                background-color: transparent;
            }
            QLabel#kicker {
                color: #6B7280;
                font-size: 10px;
                font-weight: 600;
                letter-spacing: 1.4px;
            }
            QLabel#moodTitle {
                color: #F9FAFB;
                font-size: 24px;
                font-weight: 600;
            }
            QLabel#moodConf {
                color: #9CA3AF;
                font-size: 15px;
                font-weight: 500;
            }
            QFrame#divider {
                background-color: #1F2430;
                border: none;
            }
            QComboBox {
                background-color: #1A1F29;
                color: #E5E7EB;
                border: 1px solid #2A303E;
                border-radius: 8px;
                padding: 5px 10px;
                font-size: 12px;
            }
            QComboBox::drop-down {
                border: none;
                width: 20px;
            }
            QLabel#metaLabel {
                color: #8E96A8;
                font-size: 12px;
            }
            QLabel#footerLabel {
                color: #5C6475;
                font-size: 11px;
            }
            """
        )

    def _set_dot_color(self, hex_color: str) -> None:
        self._mood_dot.setStyleSheet(
            f"background-color: {hex_color}; border-radius: 5px;"
        )

    @QtCore.Slot(QtGui.QImage, object, float)
    def _on_frame(
        self, image: QtGui.QImage, result: DetectionResult, fps: float
    ) -> None:
        self._canvas.set_frame(image, fps)
        self._latency_lbl.setText(f"{result.inference_ms:.0f} ms")

        if result.bbox is None:
            self._mood_label.setText("No face")
            self._conf_label.setText("--")
            self._set_dot_color("#4B5563")
            for emotion, bar in self._bars.items():
                bar.set_score(0.0, False)
            return

        self._mood_label.setText(result.emotion)
        self._conf_label.setText(f"{result.confidence * 100:.0f}%")
        self._set_dot_color(EMOTION_COLORS.get(result.emotion, "#94A3B8"))

        for emotion, bar in self._bars.items():
            score = result.scores.get(emotion, 0.0)
            bar.set_score(score, emotion == result.emotion)

    @QtCore.Slot(str)
    def _on_error(self, message: str) -> None:
        self._canvas.set_message(message)
        self._mood_label.setText("Offline")
        self._conf_label.setText("--")
        self._set_dot_color("#F87171")

    def _on_camera_changed(self, combo_idx: int) -> None:
        cam_idx = self._cam_combo.itemData(combo_idx)
        if cam_idx is not None:
            self._worker.switch_camera(int(cam_idx))

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        self._worker.stop()
        self._worker.wait(1500)
        super().closeEvent(event)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Minimalist native mood detection app using OpenCV DNN."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Camera device index (default: 0)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    app = QtWidgets.QApplication(sys.argv)
    app.setApplicationName("Mood")
    window = MainWindow(camera_index=args.camera)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
