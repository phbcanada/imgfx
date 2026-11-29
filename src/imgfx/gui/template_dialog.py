"""Save as Template: a name, a category, a description, and a slot name and hint for each file stage."""

from PySide6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QFormLayout, QGroupBox, QHBoxLayout, QLineEdit, QPlainTextEdit,
    QVBoxLayout,
)

from imgfx.graph import FileStage, Pipeline


class TemplateDialog(QDialog):
    def __init__(self, pipeline: Pipeline, name: str = "", parent=None, categories: list[str] = ()):
        super().__init__(parent)
        self.setWindowTitle("Save as Template")
        self.setMinimumWidth(460)
        self._name = QLineEdit(name)
        self._name.setPlaceholderText("Shown in File ▸ New from Template")
        self._description = QPlainTextEdit()
        self._description.setPlaceholderText("What it does and what kind of image it suits")
        self._description.setFixedHeight(70)
        form = QFormLayout()
        self._category = QComboBox()
        self._category.setEditable(True)
        self._category.addItems(list(categories))
        self._category.setCurrentText("")
        self._category.lineEdit().setPlaceholderText("Submenu in New from Template (empty: Other)")
        form.addRow("Name:", self._name)
        form.addRow("Category:", self._category)
        form.addRow("Description:", self._description)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        self._slots: dict[int, tuple[QLineEdit, QLineEdit]] = {}
        files = [s for s in pipeline.stages if isinstance(s, FileStage)]
        if files:
            box = QGroupBox("File slots (filled in when the template is used)")
            slot_form = QFormLayout(box)
            for n, s in enumerate(files, start=1):
                slot = QLineEdit(s.slot or f"Image {n}")
                hint = QLineEdit(s.hint)
                hint.setPlaceholderText("hint, e.g. a portrait")
                row = QHBoxLayout()
                row.addWidget(slot, 1)
                row.addWidget(hint, 2)
                slot_form.addRow(f"{pipeline.index(s.id) + 1} · {s.title}:", row)
                self._slots[s.id] = (slot, hint)
            layout.addWidget(box)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self._save = buttons.button(QDialogButtonBox.StandardButton.Save)
        self._name.textChanged.connect(lambda text: self._save.setEnabled(bool(text.strip())))
        self._save.setEnabled(bool(name.strip()))
        layout.addWidget(buttons)

    def name(self) -> str:
        return self._name.text().strip()

    def category(self) -> str:
        return self._category.currentText().strip()

    def description(self) -> str:
        return self._description.toPlainText().strip()

    def slots(self) -> dict[int, tuple[str, str]]:
        return {sid: (slot.text().strip() or f"Image {n}", hint.text().strip())
                for n, (sid, (slot, hint)) in enumerate(self._slots.items(), start=1)}
