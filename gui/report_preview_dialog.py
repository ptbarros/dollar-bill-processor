"""Send to Paul → "See exactly what will be sent": a read-only look inside a
built report zip before anything leaves the computer.

Lists every file in the zip with its size; picking a text file (logs, settings,
system info, notes) shows its full scrubbed contents, picking an image shows it.
Nothing here uploads anything.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QPlainTextEdit, QScrollArea, QSplitter, QStackedWidget, QVBoxLayout,
)

from dollar_detective import send_report as sr

_MAX_TEXT_SHOWN = 2 * 1024 * 1024


def _size(n: int) -> str:
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):.1f} MB"
    if n >= 1024:
        return f"{n / 1024:.0f} KB"
    return f"{n} bytes"


class ReportPreviewDialog(QDialog):
    def __init__(self, zip_path: Path, parent=None):
        super().__init__(parent)
        self.setWindowTitle("What will be sent to Paul")
        self.zip_path = Path(zip_path)
        entries = sr.describe_report(self.zip_path)
        total = sum(e["size"] for e in entries)

        lay = QVBoxLayout(self)
        intro = QLabel(
            f"This is the complete report: {len(entries)} file(s), {_size(total)} before "
            "compression. Pick a file to see exactly what's in it. Nothing has been sent; "
            "close this window to go back.")
        intro.setWordWrap(True)
        lay.addWidget(intro)

        split = QSplitter(Qt.Horizontal)
        self.list = QListWidget()
        for e in entries:
            item = QListWidgetItem(f"{e['name']}  ({_size(e['size'])})")
            item.setData(Qt.UserRole, e)
            self.list.addItem(item)
        split.addWidget(self.list)

        self.stack = QStackedWidget()
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.image = QLabel()
        self.image.setAlignment(Qt.AlignCenter)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.image)
        self.other = QLabel("This file can't be shown here.")
        self.other.setAlignment(Qt.AlignCenter)
        for w in (self.text, scroll, self.other):
            self.stack.addWidget(w)
        split.addWidget(self.stack)
        split.setStretchFactor(1, 3)
        lay.addWidget(split, 1)

        row = QHBoxLayout()
        row.addStretch()
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        row.addWidget(buttons)
        lay.addLayout(row)

        self.list.currentItemChanged.connect(self._show)
        if self.list.count():
            self.list.setCurrentRow(0)
        self.resize(900, 600)

    def _show(self, item, _prev=None):
        if item is None:
            return
        e = item.data(Qt.UserRole)
        with zipfile.ZipFile(self.zip_path) as z:
            data = z.read(e["name"])
        if e["kind"] == "text":
            text = data[:_MAX_TEXT_SHOWN].decode("utf-8", errors="replace")
            if len(data) > _MAX_TEXT_SHOWN:
                text += f"\n\n[... {len(data) - _MAX_TEXT_SHOWN:,} more bytes not shown here ...]"
            self.text.setPlainText(text)
            self.stack.setCurrentIndex(0)
        elif e["kind"] == "image":
            pm = QPixmap()
            if pm.loadFromData(data):
                w = max(200, self.stack.width() - 24)
                h = max(200, self.stack.height() - 24)
                self.image.setPixmap(pm.scaled(w, h, Qt.KeepAspectRatio,
                                               Qt.SmoothTransformation))
                self.stack.setCurrentIndex(1)
            else:
                self.stack.setCurrentIndex(2)
        else:
            self.stack.setCurrentIndex(2)
