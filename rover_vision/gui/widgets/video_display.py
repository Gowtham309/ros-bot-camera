"""
High-Performance Aspect-Ratio-Preserving Video Display Widget.

Features:
- Renders BGR OpenCV frames via hardware-accelerated QPainter.
- Automatically scales and centers while preserving camera aspect ratio (no stretching).
- Interactive mouse tracking: emits normalized camera pixel coordinates for 3D distance probing.
- Interactive crosshairs and overlay markers.
"""

from typing import Optional, Tuple
import numpy as np
import cv2

from PySide6.QtCore import Qt, Signal, QRectF, QPointF
from PySide6.QtGui import QImage, QPixmap, QPainter, QColor, QPen, QBrush
from PySide6.QtWidgets import QWidget, QSizePolicy


class VideoDisplayWidget(QWidget):
    """Aspect-ratio-preserving video frame display with mouse probing."""
    mouse_probed = Signal(int, int)  # Emits (u, v) in original camera image coordinates
    clicked = Signal(int, int)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMinimumSize(320, 240)
        self.setMouseTracking(True)

        self._image: Optional[QImage] = None
        self._orig_w: int = 640
        self._orig_h: int = 480
        self._render_rect: QRectF = QRectF()

        self.probe_u: int = 320
        self.probe_v: int = 240
        self.show_crosshair: bool = True

    def set_frame(self, frame_bgr: np.ndarray):
        """Update display with a new OpenCV BGR or RGB frame."""
        if frame_bgr is None or frame_bgr.size == 0:
            return

        h, w = frame_bgr.shape[:2]
        self._orig_w = w
        self._orig_h = h

        # If 3-channel BGR, convert to RGB for QImage
        if len(frame_bgr.shape) == 3:
            bytes_per_line = 3 * w
            # Use Format_BGR888 if supported or convert to RGB
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            self._image = QImage(frame_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888).copy()
        elif len(frame_bgr.shape) == 2:
            bytes_per_line = w
            self._image = QImage(frame_bgr.data, w, h, bytes_per_line, QImage.Format_Grayscale8).copy()

        self.update()

    def set_probe_point(self, u: int, v: int):
        """Set the interactive probe pixel coordinate."""
        self.probe_u = int(np.clip(u, 0, self._orig_w - 1))
        self.probe_v = int(np.clip(v, 0, self._orig_h - 1))
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, False)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)

        # Draw dark canvas background
        painter.fillRect(self.rect(), QColor("#101720"))

        if self._image is None or self._image.isNull():
            painter.setPen(QPen(QColor("#64748B"), 1))
            painter.drawText(self.rect(), Qt.AlignCenter, "NO SIGNAL / WAITING FOR STREAM")
            return

        # Calculate aspect ratio letterbox rectangle
        widget_w = self.width()
        widget_h = self.height()
        img_aspect = self._orig_w / float(self._orig_h)
        widget_aspect = widget_w / float(widget_h)

        if widget_aspect > img_aspect:
            # Fit to height, pad sides
            draw_h = widget_h
            draw_w = int(draw_h * img_aspect)
            draw_x = (widget_w - draw_w) // 2
            draw_y = 0
        else:
            # Fit to width, pad top/bottom
            draw_w = widget_w
            draw_h = int(draw_w / img_aspect)
            draw_x = 0
            draw_y = (widget_h - draw_h) // 2

        self._render_rect = QRectF(draw_x, draw_y, draw_w, draw_h)

        # Draw scaled video image
        painter.drawImage(self._render_rect, self._image)

        # Draw crosshair at probe location
        if self.show_crosshair and self._orig_w > 0:
            norm_x = self.probe_u / float(self._orig_w)
            norm_y = self.probe_v / float(self._orig_h)

            screen_x = draw_x + norm_x * draw_w
            screen_y = draw_y + norm_y * draw_h

            pen = QPen(QColor("#22D3EE"), 1.5, Qt.DashLine)
            painter.setPen(pen)
            # Crosshair lines
            painter.drawLine(QPointF(screen_x - 12, screen_y), QPointF(screen_x + 12, screen_y))
            painter.drawLine(QPointF(screen_x, screen_y - 12), QPointF(screen_x, screen_y + 12))
            # Circle
            painter.setPen(QPen(QColor("#22D3EE"), 1.5))
            painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(QPointF(screen_x, screen_y), 4, 4)

    def mouseMoveEvent(self, event):
        self._handle_mouse(event.position().x(), event.position().y())
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            u, v = self._handle_mouse(event.position().x(), event.position().y())
            self.clicked.emit(u, v)
        super().mousePressEvent(event)

    def _handle_mouse(self, mouse_x: float, mouse_y: float) -> Tuple[int, int]:
        """Convert widget screen coordinates to original camera pixel space."""
        if self._render_rect.width() <= 0 or self._render_rect.height() <= 0:
            return 320, 240

        # Check if inside render rect
        rx = self._render_rect.x()
        ry = self._render_rect.y()
        rw = self._render_rect.width()
        rh = self._render_rect.height()

        clamped_x = np.clip(mouse_x, rx, rx + rw)
        clamped_y = np.clip(mouse_y, ry, ry + rh)

        norm_x = (clamped_x - rx) / rw
        norm_y = (clamped_y - ry) / rh

        u = int(np.clip(norm_x * self._orig_w, 0, self._orig_w - 1))
        v = int(np.clip(norm_y * self._orig_h, 0, self._orig_h - 1))

        self.probe_u = u
        self.probe_v = v
        self.mouse_probed.emit(u, v)
        self.update()
        return u, v

