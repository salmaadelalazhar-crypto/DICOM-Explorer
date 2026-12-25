"""Visual preview of the full DICOM slice with the active overlapping Focus Lens frame."""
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

    def update_slice(self, image: np.ndarray, bounds: tuple[int, int, int, int]) -> None:
        arr = np.asarray(image, dtype=np.float32)
        lo, hi = float(np.percentile(arr, 1)), float(np.percentile(arr, 99))
        norm = np.clip((arr - lo) / max(hi - lo, 1e-5), 0.0, 1.0)
        gray = np.ascontiguousarray((norm * 255).astype(np.uint8))
        h, w = gray.shape
        qimg = QImage(gray.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
        pix = QPixmap.fromImage(qimg).scaled(
            self.SIZE, self.SIZE, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )

        y0, x0, y1, x1 = bounds
        pw, ph = pix.width(), pix.height()
        sx = pw / float(max(w, 1))
        sy = ph / float(max(h, 1))
        rx = int(round(x0 * sx))
        ry = int(round(y0 * sy))
        rw = max(6, int(round((x1 - x0) * sx)))
        rh = max(6, int(round((y1 - y0) * sy)))

        painter = QPainter(pix)
        painter.fillRect(rx, ry, rw, rh, QColor(34, 179, 209, 55))
        painter.setPen(QPen(QColor(116, 216, 240, 255), 3))
        painter.drawRect(rx, ry, rw, rh)
        painter.end()

        self.lbl.setPixmap(pix)
