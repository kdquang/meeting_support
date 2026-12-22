"""PySide6 Always-on-Top Translucent Overlay Window for Teams Copilot (with Mic, Think & Cost UI)."""

from __future__ import annotations

import html
import platform
import re

from PySide6.QtCore import QPoint, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QColor,
    QFont,
    QFontMetrics,
    QKeyEvent,
    QMouseEvent,
    QTextBlockFormat,
    QTextCharFormat,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMenu,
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
    padding: 2px 6px;
    font-size: 11px;
}
QLabel#CostBadge {
    color: #CBD5E1;
    background-color: rgba(255, 255, 255, 10);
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
    padding: 3px 8px;
    font-size: 11px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: rgba(255, 255, 255, 34);
}
QPushButton#MicBtnOn {
    background-color: rgba(59, 130, 246, 185);
    color: #FFFFFF;
    border: 1px solid rgba(147, 197, 253, 180);
}
QPushButton#ThinkBtnLow {
    background-color: rgba(139, 92, 246, 165);
    color: #FFFFFF;
    border: 1px solid rgba(196, 181, 253, 165);
}
QPushButton#SttBtn {
    background-color: rgba(14, 165, 233, 130);
    color: #F0F9FF;
    border: 1px solid rgba(125, 211, 252, 145);
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
}
QPushButton#SttBtn:hover {
    background-color: rgba(14, 165, 233, 195);
}
QPushButton#SttBtn::menu-indicator {
    image: none;
    width: 0px;
}
QPushButton#AiBtn {
    background-color: rgba(139, 92, 246, 135);
    color: #F5F3FF;
    border: 1px solid rgba(196, 181, 253, 150);
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
}
QPushButton#AiBtn:hover {
    background-color: rgba(139, 92, 246, 200);
}
QPushButton#AiBtn::menu-indicator {
    image: none;
    width: 0px;
}
QPushButton#LogBtn {
    background-color: rgba(245, 158, 11, 145);
    color: #FFFBEB;
    border: 1px solid rgba(252, 211, 77, 155);
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
}
QPushButton#LogBtn:hover {
    background-color: rgba(245, 158, 11, 210);
}
QPushButton#LogBtn:disabled {
    background-color: rgba(245, 158, 11, 75);
    color: rgba(255, 251, 235, 160);
}
QPushButton#ProjBtn {
    background-color: rgba(20, 184, 166, 130);
    color: #F0FDFA;
    border: 1px solid rgba(94, 234, 212, 145);
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 600;
}
QPushButton#ProjBtn:hover {
    background-color: rgba(20, 184, 166, 195);
}
QPushButton#ProjBtn::menu-indicator {
    image: none;
    width: 0px;
}
QMenu {
    background-color: #161822;
    color: #E2E8F0;
    border: 1px solid rgba(148, 163, 184, 90);
    border-radius: 6px;
    padding: 4px;
    font-size: 11px;
}
QMenu::item {
    padding: 5px 18px 5px 10px;
    border-radius: 4px;
}
QMenu::item:selected {
    background-color: rgba(56, 189, 248, 90);
    color: #FFFFFF;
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
QLabel#InterimLabel {
    color: #94A3B8;
    font-size: 11px;
    font-style: italic;
    padding: 1px 4px;
}
QTextEdit#SuggestionView {
    background-color: rgba(12, 28, 24, 195);
    color: #A7F3D0;
    border: 1px solid rgba(52, 211, 153, 70);
    border-radius: 8px;
    padding: 6px 8px;
    selection-background-color: #10B981;
}
QLabel#SuggestMetaLabel {
    color: #94A3B8;
    font-size: 10px;
    padding-right: 4px;
}
QPushButton#HistBtn {
    background-color: rgba(255, 255, 255, 14);
    color: #CBD5E1;
    border: 1px solid rgba(255, 255, 255, 18);
    border-radius: 4px;
    padding: 1px 5px;
    font-size: 10px;
    font-weight: 600;
}
QPushButton#HistBtn:disabled {
    color: rgba(148, 163, 184, 90);
    background-color: rgba(255, 255, 255, 6);
}
QLineEdit#HintInput {
    background-color: rgba(12, 18, 22, 185);
    color: #F8FAFC;
    border: 1px solid rgba(52, 211, 153, 50);
    border-radius: 6px;
    padding: 3px 8px;
    font-size: 11px;
}
QLineEdit#HintInput:focus {
    border: 1px solid rgba(52, 211, 153, 160);
}
QPushButton#HintSendBtn {
    background-color: rgba(16, 185, 129, 150);
    color: #FFFFFF;
    border: 1px solid rgba(52, 211, 153, 140);
    border-radius: 6px;
    padding: 3px 8px;
    font-size: 11px;
}
QPushButton#HintSendBtn:hover {
    background-color: rgba(16, 185, 129, 220);
}
QSplitter::handle {
    background-color: rgba(255, 255, 255, 18);
    height: 3px;
    margin: 2px 24px;
    border-radius: 1px;
}
"""

_OPTION_PREFIX_RE = re.compile(r"^(\s*[12]\.\s*(?:\([^)]+\):?)?)(.*)$")
_SOURCE_TAG_RE = re.compile(r"(\[(?:src|nguồn):[^\]]+\])", re.IGNORECASE)
_MAX_SUGGESTION_HISTORY = 10


def render_suggestion_html(raw_text: str) -> str:
    """Format raw Advisor text into scannable HTML with colored semantic tags."""
    if not raw_text:
        return ""
    html_lines: list[str] = []
    for raw_line in raw_text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        esc = html.escape(stripped)

        if stripped.startswith(("[LỖI]", "[ERROR]")):
            html_lines.append(f'<div style="color:#FCA5A5; font-weight:600;">{esc}</div>')
        elif "[NOT IN DOCS]" in stripped or "[KHÔNG CÓ TRONG TÀI LIỆU]" in stripped:
            html_lines.append(
                '<div style="margin:2px 0;"><span style="color:#FCA5A5; '
                'background-color:rgba(239,68,68,0.28); font-weight:700; padding:1px 4px;">'
                f"{esc}</span></div>"
            )
        elif "[GENERAL KNOWLEDGE]" in stripped or "[KIẾN THỨC CHUNG]" in stripped:
            html_lines.append(
                '<div style="margin:2px 0;"><span style="color:#7DD3FC; '
                'background-color:rgba(56,189,248,0.22); font-weight:700; padding:1px 4px;">'
                f"{esc}</span></div>"
            )
        elif stripped.startswith(("Q:", "Intent:", "Hỏi:", "Ý:")):
            html_lines.append(
                f'<div style="color:#94A3B8; font-size:10pt; font-style:italic; margin-bottom:3px;">'
                f"{esc}</div>"
            )
        else:
            m = _OPTION_PREFIX_RE.match(stripped)
            if m:
                head_esc = html.escape(m.group(1))
                body_esc = html.escape(m.group(2))
                body_esc = _SOURCE_TAG_RE.sub(
                    r'<span style="color:#94A3B8; font-size:9.5pt;">\1</span>',
                    body_esc,
                )
                html_lines.append(
                    '<div style="margin-top:3px;">'
                    f'<span style="color:#34D399; font-weight:700;">{head_esc}</span>'
                    f'<span style="color:#ECFDF5;">{body_esc}</span>'
                    "</div>"
                )
            else:
                line_html = _SOURCE_TAG_RE.sub(
                    r'<span style="color:#94A3B8; font-size:9.5pt;">\1</span>',
                    esc,
                )
                html_lines.append(f'<div style="color:#D1FAE5;">{line_html}</div>')

    return "".join(html_lines)


class _HintLineEdit(QLineEdit):
    """Single-line quick-intent input that clears & unfocuses on Escape."""

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Escape:
            self.clear()
            self.clearFocus()
            event.accept()
            return
        super().keyPressEvent(event)


class OverlayWindow(QWidget):
    """Frameless always-on-top two-panel overlay (Vietnamese subtitles + English suggestions)."""

    suggest_requested = Signal()
    hint_submitted = Signal(str)
    pause_toggled = Signal()
    reload_requested = Signal()
    save_requested = Signal()
    mic_toggled = Signal()
    thinking_toggled = Signal()
    stt_provider_selected = Signal(str)
    advisor_tier_selected = Signal(str)
    project_selected = Signal(str)
    project_create_requested = Signal(str)
    summarize_log_requested = Signal()
    close_requested = Signal()
    status_changed = Signal(str, str)

    def __init__(self, width: int = 760, height: int = 385) -> None:
        super().__init__()
        self._drag_offset: QPoint | None = None
        self._stealth_applied = False
        self._max_translation_lines = 400
        self._ui_font_family = "Segoe UI" if platform.system() == "Windows" else "Sans Serif"
        self._current_suggestion_raw: str = ""
        self._suggestion_history: list[tuple[str, str]] = []
        self._suggestion_index: int = -1

        # Pre-built text formats for bilingual subtitle rendering (small muted EN + crisp VI)
        self._en_char_fmt = QTextCharFormat()
        self._en_char_fmt.setFontFamily(self._ui_font_family)
        self._en_char_fmt.setFontPointSize(9.5)
        self._en_char_fmt.setForeground(QColor("#94A3B8"))

        self._vi_char_fmt = QTextCharFormat()
        self._vi_char_fmt.setFontFamily(self._ui_font_family)
        self._vi_char_fmt.setFontPointSize(11.0)
        self._vi_char_fmt.setForeground(QColor("#F8FAFC"))

        self._en_first_block_fmt = QTextBlockFormat()
        self._en_first_block_fmt.setTopMargin(0.0)
        self._en_first_block_fmt.setBottomMargin(0.0)

        self._en_block_fmt = QTextBlockFormat()
        self._en_block_fmt.setTopMargin(6.0)
        self._en_block_fmt.setBottomMargin(0.0)

        self._vi_block_fmt = QTextBlockFormat()
        self._vi_block_fmt.setTopMargin(1.0)
        self._vi_block_fmt.setBottomMargin(0.0)

        self.setWindowTitle("Teams Copilot")
        self.setFont(QFont(self._ui_font_family, 9))
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.resize(width, height)
        self.setMinimumSize(520, 240)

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
        header_vbox = QVBoxLayout(self._header)
        header_vbox.setContentsMargins(10, 6, 10, 5)
        header_vbox.setSpacing(4)

        # Row 1: Status + Controls
        row1 = QHBoxLayout()
        row1.setSpacing(5)

        self._status_dot = QLabel("●", self._header)
        self._status_dot.setStyleSheet("color: #F59E0B; font-size: 12px;")
        row1.addWidget(self._status_dot)

        self._status_label = QLabel("Đang khởi động...", self._header)
        self._status_label.setObjectName("StatusLabel")
        self._status_label.setMaximumWidth(210)
        row1.addWidget(self._status_label)

        self._docs_badge = QLabel("Docs: 0", self._header)
        self._docs_badge.setObjectName("DocsBadge")
        row1.addWidget(self._docs_badge)

        row1.addStretch(1)

        self._mic_btn = QPushButton("Mic: OFF", self._header)
        self._mic_btn.setToolTip(
            "Bật/tắt thu micro của bạn (kênh [ME]) để AI hiểu hội thoại 2 chiều (nên đeo tai nghe)"
        )
        self._mic_btn.clicked.connect(self.mic_toggled.emit)
        row1.addWidget(self._mic_btn)

        self._think_btn = QPushButton("Think: Low", self._header)
        self._think_btn.setObjectName("ThinkBtnLow")
        self._think_btn.setToolTip(
            "Chuyển mức suy luận của Gợi ý: Low (bám tài liệu kỹ hơn) ↔ Fast (minimal, siêu nhanh)"
        )
        self._think_btn.clicked.connect(self.thinking_toggled.emit)
        row1.addWidget(self._think_btn)

        self._pause_btn = QPushButton("Pause", self._header)
        self._pause_btn.setToolTip("Tạm dừng / Tiếp tục gửi âm thanh (bảo mật nội dung mật)")
        self._pause_btn.clicked.connect(self.pause_toggled.emit)
        row1.addWidget(self._pause_btn)

        self._reload_btn = QPushButton("Reload", self._header)
        self._reload_btn.setToolTip("Nạp lại tài liệu trong thư mục context/")
        self._reload_btn.clicked.connect(self.reload_requested.emit)
        row1.addWidget(self._reload_btn)

        self._save_btn = QPushButton("Save", self._header)
        self._save_btn.setObjectName("SaveBtn")
        self._save_btn.setToolTip("Lưu toàn bộ hội thoại tiếng Anh tính đến hiện tại (không mất state)")
        self._save_btn.clicked.connect(self.save_requested.emit)
        row1.addWidget(self._save_btn)

        self._suggest_btn = QPushButton("Gợi ý", self._header)
        self._suggest_btn.setObjectName("SuggestBtn")
        self._suggest_btn.setToolTip("Đề xuất 2 câu trả lời tiếng Anh từ tài liệu (Ctrl+Alt+Space)")
        self._suggest_btn.clicked.connect(self.suggest_requested.emit)
        row1.addWidget(self._suggest_btn)

        self._hide_btn = QPushButton("Ẩn", self._header)
        self._hide_btn.setToolTip("Ẩn nhanh cửa sổ (Ctrl+Alt+H để hiện lại)")
        self._hide_btn.clicked.connect(self.hide)
        row1.addWidget(self._hide_btn)

        self._close_btn = QPushButton("✕", self._header)
        self._close_btn.setObjectName("CloseBtn")
        self._close_btn.setToolTip("Tắt Teams Copilot (tự lưu nếu có câu chưa Save)")
        self._close_btn.clicked.connect(self.close_requested.emit)
        row1.addWidget(self._close_btn)

        header_vbox.addLayout(row1)

        # Row 2: Slim cost & budget indicator (B2) + Project + Log + AI Model + STT Model selectors
        row2 = QHBoxLayout()
        row2.setSpacing(5)
        self._cost_badge = QLabel("Today $0.000 | Gem $0.00/$3.00", self._header)
        self._cost_badge.setObjectName("CostBadge")
        row2.addWidget(self._cost_badge)
        row2.addStretch(1)

        self._proj_btn = QPushButton("Proj: Default ▾", self._header)
        self._proj_btn.setObjectName("ProjBtn")
        self._proj_btn.setToolTip(
            "Chọn dự án riêng biệt trong context/projects/ (chỉ nạp tài liệu & ghi log cho đúng dự án đang chọn)"
        )
        self._proj_menu = QMenu(self._proj_btn)
        self._proj_actions: dict[str, QAction] = {}
        self._proj_btn.setMenu(self._proj_menu)
        self.set_projects_ui("", [])
        row2.addWidget(self._proj_btn)

        self._log_btn = QPushButton("Log", self._header)
        self._log_btn.setObjectName("LogBtn")
        self._log_btn.setToolTip(
            "Tóm tắt cuộc họp bằng tiếng Anh gọn và tự động nối vào context/today_update.md theo ngày hôm nay"
        )
        self._log_btn.clicked.connect(self.summarize_log_requested.emit)
        row2.addWidget(self._log_btn)

        self._ai_btn = QPushButton("AI: Flash ▾", self._header)
        self._ai_btn.setObjectName("AiBtn")
        self._ai_btn.setToolTip("Chọn model Gemini cho luồng Gợi ý (Lite / Flash / Pro)")
        self._ai_menu = QMenu(self._ai_btn)
        self._ai_action_group = QActionGroup(self._ai_menu)
        self._ai_action_group.setExclusive(True)
        self._ai_actions: dict[str, QAction] = {}
        self._ai_menu_labels: dict[str, str] = {
            "lite": "Lite — Siêu nhanh / Rẻ",
            "flash": "Flash — Cân bằng (Khuyên dùng)",
            "pro": "Pro — Suy luận sâu",
        }
        for key, label in self._ai_menu_labels.items():
            act = QAction(label, self._ai_menu)
            act.setCheckable(True)
            act.triggered.connect(lambda _checked=False, t=key: self.advisor_tier_selected.emit(t))
            self._ai_action_group.addAction(act)
            self._ai_menu.addAction(act)
            self._ai_actions[key] = act
        self._ai_btn.setMenu(self._ai_menu)
        row2.addWidget(self._ai_btn)

        self._stt_btn = QPushButton("STT: AssemblyAI ▾", self._header)
        self._stt_btn.setObjectName("SttBtn")
        self._stt_btn.setToolTip("Chọn model nhận diện giọng nói (chuyển trực tiếp không cần tắt app)")
        self._stt_menu = QMenu(self._stt_btn)
        self._stt_action_group = QActionGroup(self._stt_menu)
        self._stt_action_group.setExclusive(True)
        self._stt_actions: dict[str, QAction] = {}
        self._stt_menu_labels: dict[str, str] = {
            "assemblyai": "AssemblyAI (Universal-Streaming v3)",
            "speechmatics": "Speechmatics (Realtime Enhanced)",
            "deepgram": "Deepgram (Nova-3)",
        }
        for key, label in self._stt_menu_labels.items():
            act = QAction(label, self._stt_menu)
            act.setCheckable(True)
            act.triggered.connect(lambda _checked=False, p=key: self.stt_provider_selected.emit(p))
            self._stt_action_group.addAction(act)
            self._stt_menu.addAction(act)
            self._stt_actions[key] = act
        self._stt_btn.setMenu(self._stt_menu)
        row2.addWidget(self._stt_btn)

        header_vbox.addLayout(row2)

        root_layout.addWidget(self._header)

        # --- Two resizable content panels ---
        splitter = QSplitter(Qt.Orientation.Vertical, root)
        splitter.setContentsMargins(10, 0, 10, 0)

        # Top panel: Vietnamese subtitles
        top_box = QWidget(splitter)
        top_layout = QVBoxLayout(top_box)
        top_layout.setContentsMargins(0, 0, 0, 0)
        top_layout.setSpacing(3)

        top_title = QLabel("PHỤ ĐỀ SONG NGỮ ANH – VIỆT (TỰ ĐỘNG)", top_box)
        top_title.setObjectName("PanelTitle")
        top_layout.addWidget(top_title)

        self._translation_view = QTextEdit(top_box)
        self._translation_view.setObjectName("TranslationView")
        self._translation_view.setReadOnly(True)
        self._translation_view.setFont(QFont(self._ui_font_family, 11))
        self._translation_view.setPlaceholderText("Đang lắng nghe âm thanh cuộc họp...")
        top_layout.addWidget(self._translation_view)

        self._interim_label = QLabel("", top_box)
        self._interim_label.setObjectName("InterimLabel")
        self._interim_label.setWordWrap(False)
        self._interim_label.setFixedHeight(18)
        top_layout.addWidget(self._interim_label)

        # Bottom panel: English reply suggestions + history + optional quick-intent hint
        bottom_box = QWidget(splitter)
        bottom_layout = QVBoxLayout(bottom_box)
        bottom_layout.setContentsMargins(0, 0, 0, 0)
        bottom_layout.setSpacing(3)

        bottom_header = QHBoxLayout()
        bottom_header.setContentsMargins(0, 0, 0, 0)
        bottom_header.setSpacing(4)

        bottom_title = QLabel("GỢI Ý TRẢ LỜI TIẾNG ANH (PHÍM TẮT / NÚT GỢI Ý)", bottom_box)
        bottom_title.setObjectName("PanelTitle")
        bottom_header.addWidget(bottom_title)
        bottom_header.addStretch(1)

        self._suggest_meta_label = QLabel("", bottom_box)
        self._suggest_meta_label.setObjectName("SuggestMetaLabel")
        bottom_header.addWidget(self._suggest_meta_label)

        self._hist_prev_btn = QPushButton("◀", bottom_box)
        self._hist_prev_btn.setObjectName("HistBtn")
        self._hist_prev_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._hist_prev_btn.setToolTip("Xem gợi ý trước đó")
        self._hist_prev_btn.clicked.connect(self._show_prev_suggestion)
        self._hist_prev_btn.setEnabled(False)
        bottom_header.addWidget(self._hist_prev_btn)

        self._hist_count_label = QLabel("", bottom_box)
        self._hist_count_label.setObjectName("SuggestMetaLabel")
        bottom_header.addWidget(self._hist_count_label)

        self._hist_next_btn = QPushButton("▶", bottom_box)
        self._hist_next_btn.setObjectName("HistBtn")
        self._hist_next_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._hist_next_btn.setToolTip("Xem gợi ý mới hơn")
        self._hist_next_btn.clicked.connect(self._show_next_suggestion)
        self._hist_next_btn.setEnabled(False)
        bottom_header.addWidget(self._hist_next_btn)

        bottom_layout.addLayout(bottom_header)

        self._suggestion_view = QTextEdit(bottom_box)
        self._suggestion_view.setObjectName("SuggestionView")
        self._suggestion_view.setReadOnly(True)
        self._suggestion_view.setFont(QFont(self._ui_font_family, 11))
        self._suggestion_view.setPlaceholderText(
            "Bấm phím tắt toàn cục (Ctrl+Alt+Space) hoặc nút 'Gợi ý' để nhận 2 câu trả lời tiếng Anh..."
        )
        bottom_layout.addWidget(self._suggestion_view)

        hint_row = QHBoxLayout()
        hint_row.setContentsMargins(0, 1, 0, 0)
        hint_row.setSpacing(4)

        self._hint_input = _HintLineEdit(bottom_box)
        self._hint_input.setObjectName("HintInput")
        self._hint_input.setPlaceholderText(
            "Gõ nhanh ý tiếng Việt (tùy chọn, VD: bảo chưa xong vì chờ QA) + Enter..."
        )
        self._hint_input.returnPressed.connect(self._emit_hint_submit)
        hint_row.addWidget(self._hint_input, stretch=1)

        self._hint_send_btn = QPushButton("↵", bottom_box)
        self._hint_send_btn.setObjectName("HintSendBtn")
        self._hint_send_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._hint_send_btn.setToolTip("Gửi ý định để AI diễn đạt thành tiếng Anh")
        self._hint_send_btn.clicked.connect(self._emit_hint_submit)
        hint_row.addWidget(self._hint_send_btn)

        bottom_layout.addLayout(hint_row)

        splitter.setSizes([160, 165])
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
        metrics = QFontMetrics(self._status_label.font())
        elided = metrics.elidedText(text, Qt.TextElideMode.ElideRight, self._status_label.maximumWidth())
        self._status_label.setText(elided)
        self._status_label.setToolTip(text)
        self._status_dot.setStyleSheet(f"color: {color}; font-size: 12px;")
        self.status_changed.emit(text, color)

    def set_paused_ui(self, paused: bool, reason: str | None = None) -> None:
        if paused:
            self._pause_btn.setText("Resume")
            label = reason or "Tạm dừng (Muted)"
            self.set_status(label, color="#F59E0B")
        else:
            self._pause_btn.setText("Pause")
            self.set_status("Đang nghe", color="#10B981")

    def set_mic_ui(self, enabled: bool) -> None:
        self._mic_btn.setText("Mic: ON" if enabled else "Mic: OFF")
        self._mic_btn.setObjectName("MicBtnOn" if enabled else "")
        self._mic_btn.style().unpolish(self._mic_btn)
        self._mic_btn.style().polish(self._mic_btn)

    def set_thinking_ui(self, level: str) -> None:
        is_low = level == "low"
        self._think_btn.setText("Think: Low" if is_low else "Think: Fast")
        self._think_btn.setObjectName("ThinkBtnLow" if is_low else "")
        self._think_btn.style().unpolish(self._think_btn)
        self._think_btn.style().polish(self._think_btn)

    def set_stt_provider_ui(
        self,
        provider: str,
        available_keys: dict[str, bool] | None = None,
    ) -> None:
        short_names = {
            "assemblyai": "AssemblyAI",
            "speechmatics": "Speechmatics",
            "deepgram": "Deepgram",
        }
        name = short_names.get(provider, provider)
        self._stt_btn.setText(f"STT: {name} ▾")
        for key, act in self._stt_actions.items():
            base_label = self._stt_menu_labels[key]
            if available_keys is not None and not available_keys.get(key, True):
                act.setText(f"{base_label}  [chưa có key]")
            else:
                act.setText(base_label)
            act.setChecked(key == provider)

    def set_advisor_tier_ui(
        self,
        tier: str,
        model_map: dict[str, str] | None = None,
    ) -> None:
        short_names = {"lite": "Lite", "flash": "Flash", "pro": "Pro"}
        name = short_names.get(tier, tier.capitalize())
        self._ai_btn.setText(f"AI: {name} ▾")
        active_model = (model_map or {}).get(tier, "")
        if active_model:
            self._ai_btn.setToolTip(
                f"Model Gợi ý hiện tại: {active_model} (bấm để chuyển Lite / Flash / Pro)"
            )
        for key, act in self._ai_actions.items():
            base_label = self._ai_menu_labels[key]
            model_id = (model_map or {}).get(key, "")
            act.setText(f"{base_label} ({model_id})" if model_id else base_label)
            act.setChecked(key == tier)

    def set_log_busy(self, busy: bool) -> None:
        self._log_btn.setEnabled(not busy)
        self._log_btn.setText("Logging..." if busy else "Log")

    def show_log_feedback(self, bullet_count: int | None, error: str | None = None) -> None:
        self._log_btn.setEnabled(True)
        if error:
            self._log_btn.setText("Log lỗi")
            self._log_btn.setToolTip(f"Lỗi tóm tắt/ghi log: {error}")
        elif bullet_count and bullet_count > 0:
            self._log_btn.setText(f"Logged ({bullet_count}) ✓")
            self._log_btn.setToolTip(
                f"Đã nối {bullet_count} gạch đầu dòng vào context/today_update.md"
            )
        else:
            self._log_btn.setText("Chưa có câu")
            self._log_btn.setToolTip("Chưa có hội thoại nào để tóm tắt vào today_update.md")
        QTimer.singleShot(3000, self._reset_log_button_label)

    def _reset_log_button_label(self) -> None:
        if self._log_btn.isEnabled():
            self._log_btn.setText("Log")

    def set_projects_ui(self, active_project: str, projects: list[str]) -> None:
        active = active_project.strip()
        display = active or "Default"
        short = display if len(display) <= 14 else f"{display[:13]}…"
        self._proj_btn.setText(f"Proj: {short} ▾")
        folder_desc = f"context/projects/{active}/" if active else "context/"
        self._proj_btn.setToolTip(
            f"Dự án hiện tại: {display} ({folder_desc})\n"
            "Bấm để chuyển dự án hoặc tạo dự án mới (gợi ý & log chỉ dùng tài liệu của dự án này)"
        )

        self._proj_menu.clear()
        self._proj_actions.clear()
        group = QActionGroup(self._proj_menu)
        group.setExclusive(True)

        default_act = QAction("Default (context/)", self._proj_menu)
        default_act.setCheckable(True)
        default_act.setChecked(active == "")
        default_act.triggered.connect(lambda _checked=False: self.project_selected.emit(""))
        group.addAction(default_act)
        self._proj_menu.addAction(default_act)
        self._proj_actions[""] = default_act

        if projects:
            self._proj_menu.addSeparator()
            for proj in projects:
                act = QAction(proj, self._proj_menu)
                act.setCheckable(True)
                act.setChecked(proj == active)
                act.triggered.connect(
                    lambda _checked=False, p=proj: self.project_selected.emit(p)
                )
                group.addAction(act)
                self._proj_menu.addAction(act)
                self._proj_actions[proj] = act

        self._proj_menu.addSeparator()
        new_act = QAction("+ Tạo dự án mới...", self._proj_menu)
        new_act.triggered.connect(self._prompt_new_project)
        self._proj_menu.addAction(new_act)

    def _prompt_new_project(self) -> None:
        name, ok = QInputDialog.getText(
            self,
            "Tạo dự án mới",
            "Tên thư mục dự án (chỉ dùng chữ, số, '-' hoặc '_'):",
        )
        if ok and name.strip():
            self.project_create_requested.emit(name.strip())

    def set_cost_text(
        self,
        text: str,
        warn_level: str = "normal",
        tooltip: str = "",
    ) -> None:
        self._cost_badge.setText(text)
        if tooltip:
            self._cost_badge.setToolTip(tooltip)
        if warn_level == "hard":
            self._cost_badge.setStyleSheet(
                "color: #FCA5A5; background-color: rgba(239, 68, 68, 60); "
                "border-radius: 6px; padding: 2px 7px; font-size: 11px;"
            )
        elif warn_level == "soft":
            self._cost_badge.setStyleSheet(
                "color: #FDE68A; background-color: rgba(245, 158, 11, 55); "
                "border-radius: 6px; padding: 2px 7px; font-size: 11px;"
            )
        else:
            self._cost_badge.setStyleSheet("")

    def set_docs_count(
        self,
        count: int,
        explicit_cache: bool = False,
        est_tokens: int = 0,
    ) -> None:
        tok_part = ""
        if est_tokens > 0:
            tok_part = f" ~{est_tokens / 1000.0:.1f}k" if est_tokens >= 1000 else f" ~{est_tokens}t"
        cache_part = " Cached" if explicit_cache else ""
        detail = f" ({tok_part.strip()}{cache_part})" if (tok_part or cache_part) else ""
        self._docs_badge.setText(f"Docs: {count}{detail}")

        if est_tokens > 50_000:
            self._docs_badge.setStyleSheet(
                "color: #FDE68A; background-color: rgba(245, 158, 11, 55); "
                "border-radius: 6px; padding: 2px 6px; font-size: 11px;"
            )
            self._docs_badge.setToolTip(
                f"Cảnh báo: Tài liệu lớn (~{est_tokens:,} tokens). Nên lọc bớt PDF dài trong context/docs/."
            )
        else:
            self._docs_badge.setStyleSheet("")
            self._docs_badge.setToolTip(f"Đã nạp {count} tài liệu (~{est_tokens:,} tokens ước lượng)")

    def show_save_feedback(self, filename: str | None, line_count: int) -> None:
        if filename:
            self._save_btn.setText(f"Saved ({line_count}) ✓")
            self._save_btn.setToolTip(f"Đã lưu {line_count} câu vào transcripts/{filename}")
        else:
            self._save_btn.setText("Chưa có câu")
            self._save_btn.setToolTip("Chưa có câu hội thoại tiếng Anh nào để lưu")
        QTimer.singleShot(2500, self._reset_save_button_label)

    def _reset_save_button_label(self) -> None:
        self._save_btn.setText("Save")

    def set_interim_text(self, text: str) -> None:
        cleaned = " ".join(text.split()).strip()
        if not cleaned:
            self._interim_label.setText("")
            return
        display = cleaned if len(cleaned) <= 105 else f"…{cleaned[-104:]}"
        self._interim_label.setText(f"🎙 {display}")

    def clear_interim_text(self) -> None:
        self._interim_label.setText("")

    def begin_translation_line(
        self,
        speaker: str = "THEM",
        source_en: str | None = None,
    ) -> None:
        prefix = "[ME] " if speaker == "ME" else ""
        en_clean = " ".join(source_en.split()).strip() if source_en else ""
        cursor = self._translation_view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        has_content = bool(self._translation_view.toPlainText())

        if en_clean:
            if not has_content:
                cursor.setBlockFormat(self._en_first_block_fmt)
            else:
                cursor.insertBlock(self._en_block_fmt, self._en_char_fmt)
            cursor.insertText(f"{prefix}{en_clean}", self._en_char_fmt)
            cursor.insertBlock(self._vi_block_fmt, self._vi_char_fmt)
            cursor.insertText(f"• {prefix}", self._vi_char_fmt)
        else:
            if not has_content:
                cursor.setBlockFormat(self._vi_block_fmt)
            else:
                cursor.insertBlock(self._vi_block_fmt, self._vi_char_fmt)
            cursor.insertText(f"• {prefix}", self._vi_char_fmt)

        self._trim_translation_history()
        self._translation_view.setTextCursor(cursor)
        self._translation_view.ensureCursorVisible()

    def append_translation_chunk(self, chunk: str) -> None:
        cleaned = chunk.replace("\r", "").replace("\n", " ")
        if not cleaned:
            return
        cursor = self._translation_view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(cleaned, self._vi_char_fmt)
        self._translation_view.setTextCursor(cursor)
        self._translation_view.ensureCursorVisible()

    def append_translation(
        self,
        vi_text: str,
        speaker: str = "THEM",
        source_en: str | None = None,
    ) -> None:
        cleaned = vi_text.strip()
        if not cleaned:
            return
        self.begin_translation_line(speaker=speaker, source_en=source_en)
        self.append_translation_chunk(cleaned)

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

    def consume_hint_text(self) -> str:
        """Read and clear any quick-intent text currently typed in the hint input."""
        text = self._hint_input.text().strip()
        if text:
            self._hint_input.clear()
        return text

    def _emit_hint_submit(self) -> None:
        text = self.consume_hint_text()
        self._hint_input.clearFocus()
        self.hint_submitted.emit(text)

    def _update_history_controls(self) -> None:
        total = len(self._suggestion_history)
        if total == 0:
            self._hist_count_label.setText("")
            self._hist_prev_btn.setEnabled(False)
            self._hist_next_btn.setEnabled(False)
            return
        idx = max(0, min(self._suggestion_index, total - 1))
        self._suggestion_index = idx
        self._hist_count_label.setText(f"{idx + 1}/{total}")
        self._hist_prev_btn.setEnabled(idx > 0)
        self._hist_next_btn.setEnabled(idx < total - 1)

    def _display_history_entry(self, index: int) -> None:
        if not (0 <= index < len(self._suggestion_history)):
            return
        self._suggestion_index = index
        raw_text, meta_text = self._suggestion_history[index]
        self._current_suggestion_raw = raw_text
        self._suggestion_view.setHtml(render_suggestion_html(raw_text))
        self._suggest_meta_label.setText(meta_text)
        self._update_history_controls()

    def _show_prev_suggestion(self) -> None:
        if self._suggestion_index > 0:
            self._display_history_entry(self._suggestion_index - 1)

    def _show_next_suggestion(self) -> None:
        if 0 <= self._suggestion_index < len(self._suggestion_history) - 1:
            self._display_history_entry(self._suggestion_index + 1)

    def begin_suggestion(self, hint: str = "") -> None:
        self._current_suggestion_raw = ""
        self._suggest_meta_label.setText("Đang tạo...")
        self._suggestion_view.setPlainText("")
        if hint:
            self._suggestion_view.setPlaceholderText(f"Đang diễn đạt ý: \"{hint}\"...")
        else:
            self._suggestion_view.setPlaceholderText("Đang tổng hợp gợi ý từ tài liệu...")

    def append_suggestion_chunk(self, chunk: str) -> None:
        self._current_suggestion_raw += chunk
        self._suggestion_view.setHtml(render_suggestion_html(self._current_suggestion_raw))
        sb = self._suggestion_view.verticalScrollBar()
        sb.setValue(sb.maximum())

    def finish_suggestion(self, meta_text: str = "") -> None:
        cleaned = self._current_suggestion_raw.strip()
        self._suggest_meta_label.setText(meta_text)
        if cleaned and not cleaned.startswith("("):
            self._suggestion_history.append((cleaned, meta_text))
            if len(self._suggestion_history) > _MAX_SUGGESTION_HISTORY:
                del self._suggestion_history[: len(self._suggestion_history) - _MAX_SUGGESTION_HISTORY]
            self._suggestion_index = len(self._suggestion_history) - 1
            self._update_history_controls()

    def set_suggestion_error(self, message: str) -> None:
        self._current_suggestion_raw = f"[LỖI] {message}"
        self._suggest_meta_label.setText("Lỗi")
        self._suggestion_view.setHtml(render_suggestion_html(self._current_suggestion_raw))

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
