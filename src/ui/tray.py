"""System Tray icon & quick menu for Teams Copilot (essential on Windows where Tool window has no Taskbar icon)."""

from __future__ import annotations

import logging
import platform

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QAction, QActionGroup, QColor, QFont, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QMenu, QSystemTrayIcon

logger = logging.getLogger(__name__)


def build_status_icon(dot_color: str = "#10B981") -> QIcon:
    """Render a crisp 32x32 tray badge icon programmatically (zero external image files)."""
    size = 32
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    # Dark rounded badge background
    painter.setBrush(QColor("#121319"))
    painter.setPen(QColor("#334155"))
    painter.drawRoundedRect(1, 1, size - 2, size - 2, 7, 7)

    # "TC" monogram
    font_name = "Segoe UI" if platform.system() == "Windows" else "Sans Serif"
    font = QFont(font_name, 10, QFont.Weight.Bold)
    painter.setFont(font)
    painter.setPen(QColor("#F8FAFC"))
    painter.drawText(pixmap.rect().adjusted(0, 2, -2, 0), Qt.AlignmentFlag.AlignCenter, "TC")

    # Live status dot (top-right corner)
    painter.setBrush(QColor(dot_color))
    painter.setPen(QColor("#121319"))
    painter.drawEllipse(size - 11, 2, 9, 9)

    painter.end()
    return QIcon(pixmap)


class CopilotSystemTray(QObject):
    """Manages the Windows/desktop system tray icon and context menu."""

    toggle_visibility_requested = Signal()
    suggest_requested = Signal()
    pause_toggled = Signal()
    mic_toggled = Signal()
    stt_provider_selected = Signal(str)
    advisor_tier_selected = Signal(str)
    project_selected = Signal(str)
    summarize_log_requested = Signal()
    save_requested = Signal()
    reload_requested = Signal()
    quit_requested = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._tray: QSystemTrayIcon | None = None
        self._menu: QMenu | None = None
        self._pause_action: QAction | None = None
        self._mic_action: QAction | None = None
        self._stt_actions: dict[str, QAction] = {}
        self._ai_actions: dict[str, QAction] = {}
        self._proj_menu: QMenu | None = None
        self._proj_actions: dict[str, QAction] = {}
        self._last_color: str = "#F59E0B"

        if not QSystemTrayIcon.isSystemTrayAvailable():
            logger.debug("System tray not available in current desktop environment; skipping tray icon")
            return

        tray = QSystemTrayIcon(build_status_icon(self._last_color), parent)
        tray.setToolTip("Teams Copilot — Đang khởi động...")

        menu = QMenu()

        toggle_act = menu.addAction("Hiện / Ẩn Overlay  (Ctrl+Alt+H)")
        toggle_act.triggered.connect(self.toggle_visibility_requested.emit)

        suggest_act = menu.addAction("Gợi ý trả lời  (Ctrl+Alt+Space)")
        suggest_act.triggered.connect(self.suggest_requested.emit)

        menu.addSeparator()

        self._pause_action = menu.addAction("Tạm dừng nghe  (Ctrl+Alt+P)")
        self._pause_action.triggered.connect(self.pause_toggled.emit)

        self._mic_action = menu.addAction("Bật Mic [ME]")
        self._mic_action.triggered.connect(self.mic_toggled.emit)

        stt_menu = menu.addMenu("Chọn Model STT")
        stt_group = QActionGroup(stt_menu)
        stt_group.setExclusive(True)
        for key, label in (
            ("assemblyai", "AssemblyAI (Universal-Streaming v3)"),
            ("speechmatics", "Speechmatics (Realtime Enhanced)"),
            ("deepgram", "Deepgram (Nova-3)"),
        ):
            act = stt_menu.addAction(label)
            act.setCheckable(True)
            act.triggered.connect(lambda _checked=False, p=key: self.stt_provider_selected.emit(p))
            stt_group.addAction(act)
            self._stt_actions[key] = act

        ai_menu = menu.addMenu("Chọn Model Gợi ý (AI)")
        ai_group = QActionGroup(ai_menu)
        ai_group.setExclusive(True)
        for key, label in (
            ("lite", "Lite — Siêu nhanh / Rẻ"),
            ("flash", "Flash — Cân bằng (Khuyên dùng)"),
            ("pro", "Pro — Suy luận sâu"),
        ):
            act = ai_menu.addAction(label)
            act.setCheckable(True)
            act.triggered.connect(lambda _checked=False, t=key: self.advisor_tier_selected.emit(t))
            ai_group.addAction(act)
            self._ai_actions[key] = act

        self._proj_menu = menu.addMenu("Chọn Dự án")
        self.set_projects("", [])

        log_act = menu.addAction("Tóm tắt → today_update.md")
        log_act.triggered.connect(self.summarize_log_requested.emit)

        save_act = menu.addAction("Lưu hội thoại  (Ctrl+Alt+S)")
        save_act.triggered.connect(self.save_requested.emit)

        reload_act = menu.addAction("Nạp lại tài liệu (context/)")
        reload_act.triggered.connect(self.reload_requested.emit)

        menu.addSeparator()

        quit_act = menu.addAction("Thoát Teams Copilot")
        quit_act.triggered.connect(self.quit_requested.emit)

        tray.setContextMenu(menu)
        tray.activated.connect(self._on_activated)
        tray.show()

        self._tray = tray
        self._menu = menu
        logger.info("System Tray icon initialized")

    @property
    def is_active(self) -> bool:
        return self._tray is not None

    def _on_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.toggle_visibility_requested.emit()

    def set_status(self, text: str, color: str = "#10B981") -> None:
        if self._tray is None:
            return
        self._tray.setToolTip(f"Teams Copilot — {text}")
        if color != self._last_color:
            self._last_color = color
            self._tray.setIcon(build_status_icon(color))

    def set_paused(self, paused: bool) -> None:
        if self._pause_action is not None:
            self._pause_action.setText(
                "Tiếp tục nghe  (Ctrl+Alt+P)" if paused else "Tạm dừng nghe  (Ctrl+Alt+P)"
            )

    def set_mic(self, enabled: bool) -> None:
        if self._mic_action is not None:
            self._mic_action.setText("Tắt Mic [ME]" if enabled else "Bật Mic [ME]")

    def set_stt_provider(self, provider: str) -> None:
        for key, act in self._stt_actions.items():
            act.setChecked(key == provider)

    def set_advisor_tier(self, tier: str) -> None:
        for key, act in self._ai_actions.items():
            act.setChecked(key == tier)

    def set_projects(self, active_project: str, projects: list[str]) -> None:
        if self._proj_menu is None:
            return
        active = active_project.strip()
        self._proj_menu.clear()
        self._proj_actions.clear()
        group = QActionGroup(self._proj_menu)
        group.setExclusive(True)

        default_act = self._proj_menu.addAction("Default (context/)")
        default_act.setCheckable(True)
        default_act.setChecked(active == "")
        default_act.triggered.connect(lambda _checked=False: self.project_selected.emit(""))
        group.addAction(default_act)
        self._proj_actions[""] = default_act

        if projects:
            self._proj_menu.addSeparator()
            for proj in projects:
                act = self._proj_menu.addAction(proj)
                act.setCheckable(True)
                act.setChecked(proj == active)
                act.triggered.connect(
                    lambda _checked=False, p=proj: self.project_selected.emit(p)
                )
                group.addAction(act)
                self._proj_actions[proj] = act

    def cleanup(self) -> None:
        if self._tray is not None:
            self._tray.hide()
            self._tray.deleteLater()
            self._tray = None
        if self._menu is not None:
            self._menu.deleteLater()
            self._menu = None
