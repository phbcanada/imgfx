"""One source slot in the left column: thumbnail, caption and open controls."""

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout


class SourceSlot(QFrame):
    open_requested = Signal()
    file_dropped = Signal(str)

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setAcceptDrops(True)
        self._image: QImage | None = None

        self._title = QLabel(title)
        self._title.setStyleSheet("font-weight: bold;")

        self._thumb = QLabel()
        self._thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._thumb.setMinimumSize(160, 120)
        # Ignored keeps the pixmap from driving the label's size (no resize loops).
        self._thumb.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self._thumb.setStyleSheet("background: #262626; color: #888;")

        self._caption = QLabel()
        self._caption.setWordWrap(True)

        self._open_btn = QPushButton("Open file…")
        self._open_btn.clicked.connect(self.open_requested)
        self._gen_btn = QPushButton("Generator ▾")
        self._gen_btn.setEnabled(False)
        self._gen_btn.setToolTip("Generators arrive in milestone 5")

        buttons = QHBoxLayout()
        buttons.addWidget(self._open_btn)
        buttons.addWidget(self._gen_btn)

        layout = QVBoxLayout(self)
        layout.addWidget(self._title)
        layout.addWidget(self._thumb, 1)
        layout.addWidget(self._caption)
        layout.addLayout(buttons)

        self.clear()

    # --- state ---

    def clear(self) -> None:
        self._image = None
        self._thumb.setPixmap(QPixmap())
        self._thumb.setText("Empty\n(drop an image here)")
        self._caption.setText("")
        self._caption.setStyleSheet("")

    def set_unavailable(self, reason: str) -> None:
        self.clear()
        self._thumb.setText(reason)
        for w in (self._thumb, self._caption, self._open_btn, self._gen_btn, self._title):
            w.setEnabled(False)
        self.setAcceptDrops(False)

    def set_loading(self, name: str) -> None:
        self._caption.setStyleSheet("")
        self._caption.setText(f"Loading {name}…")

    def set_image(self, image: QImage, caption: str) -> None:
        self._image = image
        self._caption.setStyleSheet("")
        self._caption.setText(caption)
        self._update_thumb()

    def set_error(self, message: str) -> None:
        self._caption.setStyleSheet("color: #e06c6c;")
        self._caption.setText(message)

    def _update_thumb(self) -> None:
        if self._image is None:
            return
        pm = QPixmap.fromImage(self._image)
        dpr = self.devicePixelRatioF()
        pm = pm.scaled(self._thumb.size() * dpr, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        pm.setDevicePixelRatio(dpr)
        self._thumb.setPixmap(pm)

    # --- events ---

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_thumb()

    def dragEnterEvent(self, event):
        urls = event.mimeData().urls()
        if len(urls) == 1 and urls[0].isLocalFile():
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.file_dropped.emit(event.mimeData().urls()[0].toLocalFile())
