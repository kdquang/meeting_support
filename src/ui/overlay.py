"""PySide6 Always-on-Top Translucent Overlay Window for Teams Copilot."""

from __future__ import annotations

from PySide6.QtCore import QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QMouseEvent, QTextCursor
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizeGrip,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from src.ui.macos_stealth import apply_macos_stealth
from src.ui.windows_stealth import apply_windows_stealth

OVERLAY_STYLESHEET = """
QWidget#RootContainer {
    background-color: rgba(18, 19, 25, 228);
    border: 1px solid rgba(255, 255, 255, 34);
    border-radius: 12px;
}
QFrame#HeaderBar {
    background-color: rgba(28, 30, 40, 235);
    border-top-left-radius: 11px;
    border-top-right-radius: 11px;
    border-bottom: 1px solid rgba(255, 255, 255, 24);
}
QLabel#StatusLabel {
    color: #E2E8F0;
    font-weight: 600;
    font-size: 12px;
}
QLabel#DocsBadge {
    color: #94A3B8;
    background-color: rgba(255, 255, 255, 14);
    border-radius: 6px;
    padding: 2px 7px;
    font-size: 11px;
}
QLabel#PanelTitle {
    color: #94A3B8;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.4px;
    padding-left: 2px;
}
QPushButton {
    background-color: rgba(255, 255, 255, 18);
    color: #E2E8F0;
    border: 1px solid rgba(255, 255, 255, 22);
    border-radius: 6px;
    padding: 3px 9px;
    font-size: 11px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: rgba(255, 255, 255, 34);
}
QPushButton#SuggestBtn {
    background-color: rgba(16, 185, 129, 190);
    color: #FFFFFF;
    border: 1px solid rgba(52, 211, 153, 180);
}
QPushButton#SuggestBtn:hover {
    background-color: rgba(16, 185, 129, 235);
}
QPushButton#SaveBtn {
    background-color: rgba(56, 189, 248, 150);
    color: #FFFFFF;
    border: 1px solid rgba(125, 211, 252, 160);
}
QPushButton#SaveBtn:hover {
    background-color: rgba(56, 189, 248, 220);
}
QPushButton#CloseBtn {
    background-color: rgba(239, 68, 68, 140);
    color: #FFFFFF;
    padding: 3px 8px;
}
QPushButton#CloseBtn:hover {
    background-color: rgba(239, 68, 68, 220);
}
QTextEdit#TranslationView {
    background-color: rgba(12, 13, 18, 170);
    color: #F8FAFC;
    border: 1px solid rgba(255, 255, 255, 16);
    border-radius: 8px;
    padding: 6px 8px;
    selection-background-color: #38BDF8;
}
QTextEdit#SuggestionView {
    background-color: rgba(12, 28, 24, 195);
    color: #A7F3D0;
    border: 1px solid rgba(52, 211, 153, 70);
    border-radius: 8px;
    padding: 6px 8px;
    selection-background-color: #10B981;
}
QSplitter::handle {
    background-color: rgba(255, 255, 255, 18);
    height: 3px;
    margin: 2px 24px;
    border-radius: 1px;
}
"""


class OverlayWindow(QWidget):
    """Frameless always-on-top two-panel overlay (Vietnamese subtitles + English suggestions)."""

    suggest_requested = Signal()
    pause_toggled = Signal()
    reload_requested = Signal()
    save_requested = Signal()
    close_requested = Signal()

    def __init__(self, width: int = 640, height: int = 340) -> None:
        super().__init__()
        self._drag_offset: QPoint | None = None
        self._stealth_applied = False
        self._max_translation_lines = 200

        self.setWindowTitle("Teams Copilot")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.resize(width, height)
        self.setMinimumSize(420, 220)

        self._build_ui()
        self.setStyleSheet(OVERLAY_STYLESHEET)

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        root = QWidget(self)
        root.setObjectName("RootContainer")
        outer.addWidget(root)

        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 6)
        root_layout.setSpacing(6)

        # --- Compact draggable header ---
        self._header = QFrame(root)
        self._header.setObjectName("HeaderBar")
        header_layout = QHBoxLayout(self._header)
        header_layout.setContentsMargins(10, 6, 10, 6)
        header_layout.setSpacing(6)

        self._status_dot = QLabel("●", self._header)
        self._status_dot.setStyleSheet("color: #F59E0B; font-size: 12px;")
        header_layout.addWidget(self._status_dot)

        self._status_label = QLabel("Đang khởi động...", self._header)
        self._status_label.setObjectName("StatusLabel")
        header_layout.addWidget(self._status_label)

        self._docs_badge = QLabel("Docs: 0", self._header)
        self._docs_badge.setObjectName("DocsBadge")
        header_layout.addWidget(self._docs_badge)

        header_layout.addStretch(1)

        self._pause_btn = QPushButton("Pause", self._header)
        self._pause_btn.setToolTip("Tạm dừng / Tiếp tục gửi âm thanh (bảo mật nội dung mật)")
        self._pause_btn.clicked.connect(self.pause_toggled.emit)
        header_layout.addWidget(self._pause_btn)

        self._reload_btn = QPushButton("Reload Docs", self._header)
        self._reload_btn.setToolTip("Nạp lại tài liệu trong thư mục context/")
        self._reload_btn.clicked.connect(self.reload_requested.emit)
        header_layout.addWidget(self._reload_btn)

        self._save_btn = QPushButton("Save", self._header)
        self._save_btn.setObjectName("SaveBtn")
        self._save_btn.setToolTip("Lưu toàn bộ hội thoại tiếng Anh tính đến hiện tại (không mất state)")
        self._save_btn.clicked.connect(self.save_requested.emit)
        header_layout.addWidget(self._save_btn)

        self._suggest_btn = QPushButton("Gợi ý", self._header)
        self._suggest_btn.setObjectName("SuggestBtn")
        self._suggest_btn.setToolTip("Đề xuất 2 câu trả lời tiếng Anh từ tài liệu")
        self._suggest_btn.clicked.connect(self.suggest_requested.emit)
        header_layout.addWidget(self._suggest_btn)

        self._hide_btn = QPushButton("Ẩn", self._header)
        self._hide_btn.setToolTip("Ẩn nhanh cửa sổ (dùng phím tắt toggle-hide để hiện lại)")
        self._hide_btn.clicked.connect(self.hide)
        header_layout.addWidget(self._hide_btn)

        self._close_btn = QPushButton("✕", self._header)
        self._close_btn.setObjectName("CloseBtn")
        self._close_btn.setToolTip("Tắt Teams Copilot")
        self._close_btn.clicked.connect(self.close_requested.emit)
        header_layout.addWidget(self._close_btn)

        root_layout.addWidget(self._header)

        # --- Two resizable content panels ---
        splitter = QSplitter(Qt.Orientation.Vertical, root)
        splitter.setContentsMargins(10, 0, 10, 0)

        # Top panel: Vietnamese subtitles
        top_box = QWidget(splitter)
        top_layout = QVBoxLayout(top_box)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(3)

        top_title = QLabel("PHỤ ĐỀ DỊCH TIẾNG VIỆT (TỰ ĐỘNG)", top_box)
        top_title.setObjectName("PanelTitle")
        top_layout.addWidget(top_title)

        self._translation_view = QTextEdit(top_box)
        self._translation_view.setObjectName("TranslationView")
        self._translation_view.setReadOnly(True)
        self._translation_view.setFont(QFont("Sans Serif", 11))
        self._translation_view.setPlaceholderText("Đang lắng nghe âm thanh cuộc họp...")
        top_layout.addWidget(self._translation_view)

        # Bottom panel: English reply suggestions
        bottom_box = QWidget(splitter)
        bottom_layout = QVBoxLayout(bottom_box)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        bottom_layout.setSpacing(3)

        bottom_title = QLabel("GỢI Ý TRẢ LỜI TIẾNG ANH (PHÍM TẮT / NÚT GỢI Ý)", bottom_box)
        bottom_title.setObjectName("PanelTitle")
        bottom_layout.addWidget(bottom_title)

        self._suggestion_view = QTextEdit(bottom_box)
        self._suggestion_view.setObjectName("SuggestionView")
        self._suggestion_view.setReadOnly(True)
        self._suggestion_view.setFont(QFont("Sans Serif", 11))
        self._suggestion_view.setPlaceholderText(
            "Bấm phím tắt toàn cục (POST /suggest) hoặc nút 'Gợi ý' để nhận 2 câu trả lời tiếng Anh..."
        )
        bottom_layout.addWidget(self._suggestion_view)

        splitter.setSizes([155, 135])
        root_layout.addWidget(splitter, stretch=1)

        # Bottom-right resize grip
        footer = QHBoxLayout()
        footer.setContentsMargins(10, 0, 6, 0)
        footer.addStretch(1)
        grip = QSizeGrip(root)
        grip.setFixedSize(14, 14)
        footer.addWidget(grip)
        root_layout.addLayout(footer)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if not self._stealth_applied:
            self._stealth_applied = apply_macos_stealth(self) or apply_windows_stealth(self)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.close_requested.emit()
        super().closeEvent(event)

    def place_top_center(self) -> None:
        """Position overlay near the top-center of the primary screen (right under webcam)."""
        screen = self.screen()
        if screen is None:
            return
        geo = screen.availableGeometry()
        x = geo.x() + (geo.width() - self.width()) // 2
        y = geo.y() + 18
        self.move(x, y)

    # --- Public UI update methods ---

    def set_status(self, text: str, color: str = "#10B981") -> None:
        self._status_label.setText(text)
        self._status_dot.setStyleSheet(f"color: {color}; font-size: 12px;")

    def set_paused_ui(self, paused: bool) -> None:
        if paused:
            self._pause_btn.setText("Resume")
            self.set_status("Tạm dừng (Muted)", color="#F59E0B")
        else:
            self._pause_btn.setText("Pause")
            self.set_status("Đang nghe", color="#10B981")

    def set_docs_count(self, count: int, explicit_cache: bool = False) -> None:
        suffix = " (Cached)" if explicit_cache else ""
        self._docs_badge.setText(f"Docs: {count}{suffix}")

    def show_save_feedback(self, filename: str | None, line_count: int) -> None:
        """Briefly flash save feedback on the Save button without touching panels/state."""
        if filename:
            self._save_btn.setText(f"Saved ({line_count}) ✓")
            self._save_btn.setToolTip(f"Đã lưu {line_count} câu vào transcripts/{filename}")
        else:
            self._save_btn.setText("Chưa có câu")
            self._save_btn.setToolTip("Chưa có câu hội thoại tiếng Anh nào để lưu")
        QTimer.singleShot(2500, self._reset_save_button_label)

    def _reset_save_button_label(self) -> None:
        self._save_btn.setText("Save")

    def append_translation(self, vi_text: str, speaker: str = "THEM") -> None:
        cleaned = vi_text.strip()
        if not cleaned:
            return
        prefix = "[ME] " if speaker == "ME" else ""
        cursor = self._translation_view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if not self._translation_view.toPlainText():
            cursor.insertText(f"{prefix}{cleaned}")
        else:
            cursor.insertText(f"\n• {prefix}{cleaned}")
        self._trim_translation_history()
        self._translation_view.setTextCursor(cursor)
        self._translation_view.ensureCursorVisible()

    def _trim_translation_history(self) -> None:
        doc = self._translation_view.document()
        if doc.blockCount() > self._max_translation_lines:
            cursor = QTextCursor(doc)
            cursor.movePosition(QTextCursor.MoveOperation.Start)
            cursor.movePosition(
                QTextCursor.MoveOperation.Down,
                QTextCursor.MoveMode.KeepAnchor,
                doc.blockCount() - self._max_translation_lines,
            )
            cursor.removeSelectedText()

    def begin_suggestion(self) -> None:
        self._suggestion_view.setPlainText("")
        self._suggestion_view.setPlaceholderText("Đang tổng hợp gợi ý từ tài liệu...")

    def append_suggestion_chunk(self, chunk: str) -> None:
        cursor = self._suggestion_view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(chunk)
        self._suggestion_view.setTextCursor(cursor)
        self._suggestion_view.ensureCursorVisible()

    def set_suggestion_error(self, message: str) -> None:
        self._suggestion_view.setPlainText(f"[LỖI] {message}")

    def toggle_visibility(self) -> None:
        if self.isVisible():
            self.hide()
        else:
            self.show()
            self.raise_()

    # --- Dragging via header bar ---

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position().toPoint()
            if self._header.geometry().contains(pos):
                self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = None
        super().mouseReleaseEvent(event)
