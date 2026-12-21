"""Built-in Windows global keyboard shortcuts via Win32 RegisterHotKey + Qt native event filter.

Zero third-party hotkey libraries or AutoHotkey needed on Windows:
  - Ctrl + Alt + Space : Trigger English reply suggestion
  - Ctrl + Alt + H     : Toggle Overlay visibility (Panic Hide)
  - Ctrl + Alt + P     : Pause / Resume listening
  - Ctrl + Alt + S     : Save English transcript snapshot
"""

from __future__ import annotations

from collections.abc import Callable
import ctypes
import logging
import platform
from typing import Any

from PySide6.QtCore import QAbstractNativeEventFilter, QCoreApplication

logger = logging.getLogger(__name__)

WM_HOTKEY = 0x0312
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_NOREPEAT = 0x4000

VK_SPACE = 0x20
VK_H = 0x48
VK_P = 0x50
VK_S = 0x53

HOTKEY_SUGGEST = 101
HOTKEY_HIDE = 102
HOTKEY_PAUSE = 103
HOTKEY_SAVE = 104

HOTKEY_SPECS = [
    (HOTKEY_SUGGEST, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, VK_SPACE, "Ctrl+Alt+Space (Suggest)"),
    (HOTKEY_HIDE, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, VK_H, "Ctrl+Alt+H (Hide/Show)"),
    (HOTKEY_PAUSE, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, VK_P, "Ctrl+Alt+P (Pause/Resume)"),
    (HOTKEY_SAVE, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, VK_S, "Ctrl+Alt+S (Save)"),
]


class _WinHotkeyEventFilter(QAbstractNativeEventFilter):
    def __init__(self, handlers: dict[int, Callable[[], None]]) -> None:
        super().__init__()
        self._handlers = handlers

    def nativeEventFilter(self, eventType: Any, message: Any):  # noqa: N802
        if eventType in (
            b"windows_dispatcher_MSG",
            "windows_dispatcher_MSG",
            b"windows_generic_MSG",
            "windows_generic_MSG",
        ):
            from ctypes import wintypes

            msg = wintypes.MSG.from_address(int(message))
            if msg.message == WM_HOTKEY:
                handler = self._handlers.get(int(msg.wParam))
                if handler is not None:
                    handler()
                    return True, 0
        return False, 0


class WindowsHotkeyManager:
    """Registers and cleans up native Win32 global hotkeys (safe no-op on non-Windows OS)."""

    def __init__(
        self,
        on_suggest: Callable[[], None] | None = None,
        on_toggle_hide: Callable[[], None] | None = None,
        on_toggle_pause: Callable[[], None] | None = None,
        on_save: Callable[[], None] | None = None,
    ) -> None:
        self._handlers: dict[int, Callable[[], None]] = {}
        if on_suggest:
            self._handlers[HOTKEY_SUGGEST] = on_suggest
        if on_toggle_hide:
            self._handlers[HOTKEY_HIDE] = on_toggle_hide
        if on_toggle_pause:
            self._handlers[HOTKEY_PAUSE] = on_toggle_pause
        if on_save:
            self._handlers[HOTKEY_SAVE] = on_save

        self._registered_ids: list[int] = []
        self._filter: _WinHotkeyEventFilter | None = None

    def register(self) -> list[str]:
        if platform.system() != "Windows":
            return []

        user32 = ctypes.windll.user32
        active: list[str] = []
        for hotkey_id, modifiers, vk, label in HOTKEY_SPECS:
            if hotkey_id not in self._handlers:
                continue
            if user32.RegisterHotKey(None, hotkey_id, modifiers, vk):
                self._registered_ids.append(hotkey_id)
                active.append(label)
                logger.info("Registered Windows global hotkey: %s", label)
            else:
                logger.warning("Could not register Windows hotkey %s (already in use?)", label)

        if self._registered_ids:
            app = QCoreApplication.instance()
            if app is not None:
                self._filter = _WinHotkeyEventFilter(self._handlers)
                app.installNativeEventFilter(self._filter)
        return active

    def unregister(self) -> None:
        if platform.system() != "Windows":
            return

        if self._filter is not None:
            app = QCoreApplication.instance()
            if app is not None:
                app.removeNativeEventFilter(self._filter)
            self._filter = None

        user32 = ctypes.windll.user32
        for hotkey_id in self._registered_ids:
            try:
                user32.UnregisterHotKey(None, hotkey_id)
            except Exception:
                pass
        self._registered_ids.clear()
