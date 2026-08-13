"""AtlasView: shows the source atlas with a rectangle + number drawn over
every detected frame, plus hover highlighting (spec section 8).

Also renders every detected grid boundary as a draggable line: since every
frame currently comes from one shared grid, a boundary is normally shared
by several frames at once (every frame in the row/column touching it) --
dragging it moves that shared line, reshaping every frame that touches it
together, rather than resizing one frame in isolation. This is the manual-
correction path for when automatic detection is *close* but not quite
right (an offset a few pixels off, one row taller than it should be),
complementing Grid Override (which replaces the whole grid at once) and
frame removal (which only ever discards a whole frame, never reshapes one).
"""
from __future__ import annotations

from PIL import Image
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QGraphicsLineItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
)

from ..core.models import AtlasAnalysis, Frame
from .qt_image import pil_to_qimage

NORMAL_COLOR = QColor(255, 60, 60)
HOVER_COLOR = QColor(255, 220, 0)

# How close a drag can push one boundary line to its neighbor before it's
# clamped -- without a floor, two adjacent lines could collide or cross,
# producing a frame with zero or negative size.
MIN_LINE_GAP = 4
# A boundary line itself is visually 1-2px, far too thin to reliably grab
# with a mouse -- give it a wider invisible hit region centered on the
# line instead (this only affects hit-testing/cursor, not what's drawn).
LINE_HIT_PADDING = 5


class _FrameRectItem(QGraphicsRectItem):
    def __init__(self, frame_index: int, rect: QRectF, view: "AtlasView"):
        super().__init__(rect)
        self.frame_index = frame_index
        self._view = view
        self.setAcceptHoverEvents(True)
        self.setCursor(Qt.PointingHandCursor)
        self.normal_pen = QPen(NORMAL_COLOR, 2)
        self.normal_pen.setCosmetic(True)
        self.hover_pen = QPen(HOVER_COLOR, 3)
        self.hover_pen.setCosmetic(True)
        self.setPen(self.normal_pen)

    def hoverEnterEvent(self, event) -> None:
        self.setPen(self.hover_pen)
        self._view.frame_hovered.emit(self.frame_index)
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event) -> None:
        self.setPen(self.normal_pen)
        super().hoverLeaveEvent(event)

    def mousePressEvent(self, event) -> None:
        self._view.frame_clicked.emit(self.frame_index)
        super().mousePressEvent(event)


class _GridLineItem(QGraphicsLineItem):
    """One shared grid boundary -- draggable along its perpendicular axis
    (a vertical line drags horizontally, adjusting a column boundary; a
    horizontal line drags vertically, adjusting a row boundary). Dragging
    only moves this line's own on-screen position and reports live
    position updates back to the owning AtlasView for clamping/bookkeeping
    -- it does not reshape any frame rectangles itself. AtlasView applies
    the final result to the real frame list only once the drag finishes
    (see _commit_line_drag), then triggers a full, clean redraw the same
    way every other detection/override result already does.
    """

    def __init__(self, orientation: str, line_index: int, position: float, span: tuple[float, float], view: "AtlasView"):
        super().__init__()
        self.orientation = orientation  # 'v' or 'h'
        self.line_index = line_index
        self.position = position
        self._span = span
        self._view = view
        self._dragging = False

        self.setAcceptHoverEvents(True)
        self.setZValue(3)
        self.setCursor(Qt.SizeHorCursor if orientation == "v" else Qt.SizeVerCursor)
        self._pen_normal = QPen(NORMAL_COLOR, 1)
        self._pen_normal.setCosmetic(True)
        self._pen_active = QPen(HOVER_COLOR, 2)
        self._pen_active.setCosmetic(True)
        self.setPen(self._pen_normal)
        self._sync_geometry()

    def _sync_geometry(self) -> None:
        lo, hi = self._span
        if self.orientation == "v":
            self.setLine(self.position, lo, self.position, hi)
        else:
            self.setLine(lo, self.position, hi, self.position)

    def set_position(self, position: float) -> None:
        self.position = position
        self._sync_geometry()

    def shape(self) -> QPainterPath:
        # Wider invisible grab region than the visible line itself (see
        # LINE_HIT_PADDING) -- a real click never needs pixel precision.
        path = QPainterPath()
        lo, hi = self._span
        pad = LINE_HIT_PADDING
        if self.orientation == "v":
            path.addRect(self.position - pad, lo, pad * 2, hi - lo)
        else:
            path.addRect(lo, self.position - pad, hi - lo, pad * 2)
        return path

    def boundingRect(self) -> QRectF:
        return self.shape().boundingRect()

    def hoverEnterEvent(self, event) -> None:
        self.setPen(self._pen_active)
        super().hoverEnterEvent(event)

    def hoverLeaveEvent(self, event) -> None:
        if not self._dragging:
            self.setPen(self._pen_normal)
        super().hoverLeaveEvent(event)

    def mousePressEvent(self, event) -> None:
        self._dragging = True
        self.setPen(self._pen_active)
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        if not self._dragging:
            return
        pos = event.scenePos()
        target = pos.x() if self.orientation == "v" else pos.y()
        self._view._drag_line(self, target)
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        self._dragging = False
        self.setPen(self._pen_normal)
        self._view._finish_line_drag()
        event.accept()


class AtlasView(QGraphicsView):
    frame_clicked = Signal(int)
    frame_hovered = Signal(int)
    # Emitted once a boundary-line drag finishes, carrying the complete,
    # reshaped frame list (every frame, not just the ones touching the
    # dragged line) -- the caller is expected to turn this into a new
    # AtlasAnalysis (see FrameDetector.apply_manual_frames) and feed it
    # back through the normal detection-result pipeline.
    frames_adjusted = Signal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setRenderHint(QPainter.Antialiasing, True)
        self.setRenderHint(QPainter.SmoothPixmapTransform, True)
        self.setBackgroundBrush(QBrush(QColor(30, 30, 30)))
        self._rect_items: dict[int, _FrameRectItem] = {}
        self._has_content = False

        # Editable-grid bookkeeping -- rebuilt from scratch every time
        # set_atlas() runs. col_lines/row_lines are the *current* boundary
        # positions (mutated live while dragging); frame_edges maps each
        # original frame's index to which line index bounds it on each
        # side, so the edited frame list can be reconstructed purely from
        # "where do this frame's four bounding lines currently sit" once a
        # drag finishes.
        self._original_frames: list[Frame] = []
        self._col_lines: list[float] = []
        self._row_lines: list[float] = []
        self._frame_edges: dict[int, dict[str, int]] = {}
        self._atlas_width = 0
        self._atlas_height = 0

    def set_atlas(self, atlas_image: Image.Image, analysis: AtlasAnalysis) -> None:
        self._scene.clear()
        self._rect_items.clear()

        qimage = pil_to_qimage(atlas_image)
        pixmap_item = self._scene.addPixmap(QPixmap.fromImage(qimage))
        pixmap_item.setZValue(-1)
        self._scene.setSceneRect(QRectF(0, 0, qimage.width(), qimage.height()))
        self._atlas_width = qimage.width()
        self._atlas_height = qimage.height()

        for frame in analysis.frames:
            rect = QRectF(frame.x, frame.y, frame.width, frame.height)
            item = _FrameRectItem(frame.index, rect, self)
            self._scene.addItem(item)

            label = QGraphicsSimpleTextItem(str(frame.index + 1), item)
            label.setPos(frame.x + 4, frame.y + 2)
            label.setBrush(QBrush(QColor(255, 255, 0)))
            label.setZValue(2)

            self._rect_items[frame.index] = item

        self._build_grid_lines(analysis.frames)

        self._has_content = True
        self._fit()

    def _build_grid_lines(self, frames: list[Frame]) -> None:
        """Derive the shared boundary lines from the frame list itself
        (rather than needing the detector to hand over its own internal
        grid geometry): the sorted, de-duplicated set of every frame's left/
        right edges are the column lines, top/bottom edges are the row
        lines. Two frames that share an edge (the normal case -- adjacent
        cells in the same grid) automatically collapse onto the same line
        here since their coordinates are identical; a real gap between
        cells (e.g. detected packing spacing) just as naturally produces
        two separate, independently-draggable lines instead of one shared
        one -- exactly the right behavior for each case without needing to
        special-case it.
        """
        self._original_frames = list(frames)
        self._frame_edges = {}

        if not frames:
            self._col_lines = []
            self._row_lines = []
            return

        self._col_lines = sorted({f.x for f in frames} | {f.x + f.width for f in frames})
        self._row_lines = sorted({f.y for f in frames} | {f.y + f.height for f in frames})
        col_index = {pos: i for i, pos in enumerate(self._col_lines)}
        row_index = {pos: i for i, pos in enumerate(self._row_lines)}

        for f in frames:
            self._frame_edges[f.index] = {
                "left": col_index[f.x],
                "right": col_index[f.x + f.width],
                "top": row_index[f.y],
                "bottom": row_index[f.y + f.height],
            }

        for i, x in enumerate(self._col_lines):
            self._scene.addItem(_GridLineItem("v", i, x, (0, self._atlas_height), self))
        for i, y in enumerate(self._row_lines):
            self._scene.addItem(_GridLineItem("h", i, y, (0, self._atlas_width), self))

    # -- boundary dragging ------------------------------------------------
    def _drag_line(self, item: "_GridLineItem", target: float) -> None:
        positions = self._col_lines if item.orientation == "v" else self._row_lines
        axis_max = self._atlas_width if item.orientation == "v" else self._atlas_height
        idx = item.line_index

        lo = positions[idx - 1] + MIN_LINE_GAP if idx > 0 else 0.0
        hi = positions[idx + 1] - MIN_LINE_GAP if idx < len(positions) - 1 else float(axis_max)
        if hi < lo:
            return  # neighbors already at the minimum gap -- nothing to do
        clamped = max(lo, min(hi, target))

        positions[idx] = clamped
        item.set_position(clamped)

    def _finish_line_drag(self) -> None:
        """A drag just ended -- reconstruct every frame's box from the
        (possibly now-adjusted) shared line positions and hand the whole
        thing off to the caller. Rebuilt from _original_frames rather than
        the live rect items, since rect geometry was never touched during
        the drag (see the module docstring for why) -- only the line
        positions themselves changed.
        """
        if not self._original_frames:
            return
        new_frames: list[Frame] = []
        for f in self._original_frames:
            edges = self._frame_edges[f.index]
            x = self._col_lines[edges["left"]]
            right = self._col_lines[edges["right"]]
            y = self._row_lines[edges["top"]]
            bottom = self._row_lines[edges["bottom"]]
            new_frames.append(
                Frame(
                    index=f.index,
                    x=round(x),
                    y=round(y),
                    width=round(right - x),
                    height=round(bottom - y),
                    enabled=f.enabled,
                )
            )
        self.frames_adjusted.emit(new_frames)

    def highlight_frame(self, frame_index: int) -> None:
        for index, item in self._rect_items.items():
            item.setPen(item.hover_pen if index == frame_index else item.normal_pen)

    def clear(self) -> None:
        self._scene.clear()
        self._rect_items.clear()
        self._original_frames = []
        self._col_lines = []
        self._row_lines = []
        self._frame_edges = {}
        self._has_content = False

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        if self._has_content and self._scene.sceneRect().isValid():
            self.fitInView(self._scene.sceneRect(), Qt.KeepAspectRatio)
