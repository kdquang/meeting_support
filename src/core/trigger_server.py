"""Local HTTP Trigger Server (127.0.0.1:8765) for OS global shortcuts (A4: single debounce in app)."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import logging
from typing import Any

from aiohttp import web

from src.config import AppConfig

logger = logging.getLogger(__name__)

AsyncHandler = Callable[[], Awaitable[Any] | Any]


async def _run_handler(handler: AsyncHandler | None) -> Any:
    if handler is None:
        return True
    res = handler()
    if asyncio.iscoroutine(res):
        return await res
    return res


class TriggerServer:
    """Lightweight aiohttp server listening on loopback for global keyboard shortcuts."""

    def __init__(
        self,
        config: AppConfig,
        on_suggest: AsyncHandler | None = None,
        on_toggle_hide: AsyncHandler | None = None,
        on_toggle_pause: AsyncHandler | None = None,
        on_reload_context: AsyncHandler | None = None,
        on_save_transcript: AsyncHandler | None = None,
    ) -> None:
        self._config = config
        self._on_suggest = on_suggest
        self._on_toggle_hide = on_toggle_hide
        self._on_toggle_pause = on_toggle_pause
        self._on_reload_context = on_reload_context
        self._on_save_transcript = on_save_transcript

        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None

    def _build_app(self) -> web.Application:
        app = web.Application()
        app.router.add_post("/suggest", self._handle_suggest)
        app.router.add_post("/toggle-hide", self._handle_toggle_hide)
        app.router.add_post("/toggle-pause", self._handle_toggle_pause)
        app.router.add_post("/reload-context", self._handle_reload_context)
        app.router.add_post("/save-transcript", self._handle_save_transcript)
        app.router.add_get("/health", self._handle_health)
        return app

    async def _handle_health(self, request: web.Request) -> web.Response:
        return web.json_response({"status": "ok"})

    async def _handle_suggest(self, request: web.Request) -> web.Response:
        # A4: Debounce is owned exclusively by TeamsCopilotApp so UI, hotkey, and HTTP share one clock.
        accepted = await _run_handler(self._on_suggest)
        if accepted is False:
            return web.json_response({"status": "debounced"}, status=429)
        return web.json_response({"status": "triggered"})

    async def _handle_toggle_hide(self, request: web.Request) -> web.Response:
        await _run_handler(self._on_toggle_hide)
        return web.json_response({"status": "toggled_hide"})

    async def _handle_toggle_pause(self, request: web.Request) -> web.Response:
        await _run_handler(self._on_toggle_pause)
        return web.json_response({"status": "toggled_pause"})

    async def _handle_reload_context(self, request: web.Request) -> web.Response:
        asyncio.create_task(_run_handler(self._on_reload_context), name="trigger-reload")
        return web.json_response({"status": "reloading"})

    async def _handle_save_transcript(self, request: web.Request) -> web.Response:
        await _run_handler(self._on_save_transcript)
        return web.json_response({"status": "saved"})

    async def start(self) -> None:
        if self._runner is not None:
            return
        app = self._build_app()
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        self._site = web.TCPSite(
            self._runner,
            host=self._config.http_host,
            port=self._config.http_port,
        )
        await self._site.start()
        logger.info(
            "Trigger HTTP server listening at http://%s:%d (POST /suggest, /toggle-hide, /toggle-pause, /save-transcript)",
            self._config.http_host,
            self._config.http_port,
        )

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
            self._site = None
            logger.info("Stopped Trigger HTTP server cleanly")
