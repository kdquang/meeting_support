"""Windows 10 (2004+) / Windows 11 screen-sharing stealth via SetWindowDisplayAffinity."""

from __future__ import annotations

import ctypes
import logging
import platform
from typing import Any

logger = logging.getLogger(__name__)

# Excludes window from screen capture / screen sharing (Windows 10 version 2004+)
WDA_EXCLUDEFROMCAPTURE = 0x00000011


def apply_windows_stealth(widget: Any) -> bool:
    """Hide the Qt overlay window from Windows screen sharing (Teams, Meet, Zoom, OBS).

    Returns True if SetWindowDisplayAffinity succeeded (Windows only).
    """
    if platform.system() != "Windows":
        return False

    try:
        hwnd = int(widget.winId())
        ok = ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
        if not ok:
            logger.warning("SetWindowDisplayAffinity returned False (Windows < 10 2004?)")
            return False
        logger.info("Applied Windows WDA_EXCLUDEFROMCAPTURE stealth mode successfully")
        return True
    except Exception as exc:
        logger.warning("Failed to apply Windows stealth mode: %s", exc)
        return False
