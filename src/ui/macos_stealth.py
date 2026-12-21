"""macOS screen-sharing stealth helper (NSWindowSharingNone via PyObjC)."""

from __future__ import annotations

import logging
import platform
from typing import Any

logger = logging.getLogger(__name__)


def apply_macos_stealth(widget: Any) -> bool:
    """Hide the Qt overlay window from macOS screen capture / Teams screen sharing.

    Returns True if NSWindowSharingNone was successfully applied (macOS only).
    """
    if platform.system() != "Darwin":
        return False

    try:
        import ctypes
        import objc
        from Cocoa import NSWindowSharingNone

        # Qt's winId() returns a pointer to the underlying NSView on macOS
        ns_view_ptr = int(widget.winId())
        ns_view = objc.objc_object(c_void_p=ctypes.c_void_p(ns_view_ptr))
        ns_window = ns_view.window()
        if ns_window is None:
            logger.warning("Could not resolve NSWindow from Qt widget winId()")
            return False
        ns_window.setSharingType_(NSWindowSharingNone)
        logger.info("Applied macOS NSWindowSharingNone stealth mode successfully")
        return True
    except Exception as exc:
        logger.warning("Failed to apply macOS stealth mode: %s", exc)
        return False
