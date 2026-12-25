"""Visual preview of the DICOM slice with active spatial region highlight."""
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget


class RegionMapView(QWidget):
    SIZE = 380

    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.lbl = QLabel()
        self.lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.lbl)

    def update_slice(self, image: np.ndarray, grid_size: int, active_row: int, active_col: int) -> None:
        arr = np.asarray(image, dtype=np.float32)
        lo, hi = float(np.percentile(arr, 1)), float(np.percentile(arr, 99))
        norm = np.clip((arr - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
        gray = np.ascontiguousarray((norm * 255).astype(np.uint8))
        h, w = gray.shape
        qimg = QImage(gray.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
        pix = QPixmap.fromImage(qimg).scaled(
            self.SIZE, self.SIZE, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )

        painter = QPainter(pix)
        pw, ph = pix.width(), pix.height()
        painter.setPen(QPen(QColor(116, 216, 240, 110), 1))
        for i in range(1, grid_size):
            painter.drawLine(0, int(i * ph / grid_size), pw, int(i * ph / grid_size))
            painter.drawLine(int(i * pw / grid_size), 0, int(i * pw / grid_size), ph)

        x0 = int(active_col * pw / grid_size)
        y0 = int(active_row * ph / grid_size)
        rw = int((active_col + 1) * pw / grid_size) - x0
        rh = int((active_row + 1) * ph / grid_size) - y0
        painter.fillRect(x0, y0, rw, rh, QColor(34, 179, 209, 70))
        painter.setPen(QPen(QColor(116, 216, 240, 255), 3))
        painter.drawRect(x0, y0, rw, rh)
        painter.end()

        self.lbl.setPixmap(pix)
