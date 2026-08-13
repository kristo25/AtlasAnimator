"""BatchProgressDialog: progress + results UI for converting multiple
atlases in one go (spec extension: batch conversion)."""
from __future__ import annotations

from PySide6.QtCore import QUrl, Qt
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from ..core.batch_processor import BatchItemResult


class BatchProgressDialog(QDialog):
    def __init__(self, total_files: int, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Batch Convert")
        self.setMinimumSize(600, 440)
        self.setModal(True)

        layout = QVBoxLayout(self)

        self._status_label = QLabel("Starting...")
        layout.addWidget(self._status_label)

        layout.addWidget(QLabel("Overall progress:"))
        self._file_progress = QProgressBar()
        self._file_progress.setRange(0, max(1, total_files))
        layout.addWidget(self._file_progress)

        layout.addWidget(QLabel("Current file:"))
        self._frame_progress = QProgressBar()
        self._frame_progress.setRange(0, 1)
        layout.addWidget(self._frame_progress)

        self._log = QListWidget()
        self._log.setAlternatingRowColors(True)
        self._log.itemDoubleClicked.connect(self._open_item_folder)
        layout.addWidget(self._log, 1)

        hint = QLabel("Double-click a finished item to open its output folder.")
        hint.setStyleSheet("color: #888; font-size: 11px;")
        layout.addWidget(hint)

        self._summary_label = QLabel("")
        self._summary_label.setStyleSheet("font-weight: bold;")
        layout.addWidget(self._summary_label)

        button_row = QHBoxLayout()
        button_row.addStretch(1)
        self._close_btn = QPushButton("Close")
        self._close_btn.setEnabled(False)
        self._close_btn.clicked.connect(self.accept)
        button_row.addWidget(self._close_btn)
        layout.addLayout(button_row)

    def on_file_started(self, index: int, total: int, filename: str) -> None:
        self._status_label.setText(f"Processing {index} / {total}: {filename}")
        self._file_progress.setMaximum(max(1, total))
        self._file_progress.setValue(index - 1)
        self._frame_progress.setRange(0, 1)
        self._frame_progress.setValue(0)

    def on_export_progress(self, index: int, total: int, frame: int, frame_total: int) -> None:
        self._frame_progress.setMaximum(max(1, frame_total))
        self._frame_progress.setValue(frame)

    def on_finished(self, results: list[BatchItemResult]) -> None:
        self._file_progress.setValue(self._file_progress.maximum())
        self._frame_progress.setValue(self._frame_progress.maximum())

        succeeded = sum(1 for r in results if r.success)
        failed = len(results) - succeeded

        for result in results:
            item = QListWidgetItem()
            if result.success:
                text = (
                    f"[OK]  {result.source_path.name}  ->  {result.output_path.name}"
                    f"   ({result.frame_count} frames, {result.confidence * 100:.0f}% confidence)"
                )
                if result.warnings:
                    text += "   [!] " + "; ".join(result.warnings)
                folder = str(result.output_path.parent)
            else:
                text = f"[FAILED]  {result.source_path.name}  -  {result.error}"
                folder = str(result.source_path.parent)
            item.setText(text)
            item.setData(Qt.UserRole, folder)
            self._log.addItem(item)

        self._status_label.setText("Done.")
        self._summary_label.setText(
            f"{succeeded} succeeded, {failed} failed out of {len(results)} file(s)."
        )
        self._close_btn.setEnabled(True)

    def _open_item_folder(self, item: QListWidgetItem) -> None:
        folder = item.data(Qt.UserRole)
        if folder:
            QDesktopServices.openUrl(QUrl.fromLocalFile(folder))
