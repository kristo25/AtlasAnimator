"""Small shared helper for converting Pillow images to Qt pixmaps.

Kept in one place because the PIL -> QImage conversion has a real gotcha:
QImage can be constructed directly over a raw bytes buffer without copying
it, but that buffer must then outlive the QImage. ``.copy()`` forces Qt to
own its own memory immediately, which is worth the small extra cost to
avoid a use-after-free footgun.
"""
from __future__ import annotations

from PIL import Image
from PySide6.QtGui import QImage, QPixmap


def pil_to_qimage(image: Image.Image) -> QImage:
    rgba = image.convert("RGBA")
    data = rgba.tobytes("raw", "RGBA")
    qimage = QImage(data, rgba.width, rgba.height, QImage.Format_RGBA8888)
    return qimage.copy()


def pil_to_pixmap(image: Image.Image) -> QPixmap:
    return QPixmap.fromImage(pil_to_qimage(image))
