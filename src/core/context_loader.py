"""Pre-meeting project document loader and lazy Gemini Context Cache manager (A1)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import logging
from pathlib import Path
import re
import time

from google import genai
from google.genai import types
from pypdf import PdfReader

from src.config import Settings
from src.core.prompts import build_advisor_system_prompt
from src.core.usage_tracker import UsageTracker

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}
CACHE_DISPLAY_NAME = "teams-copilot-meeting-context"
CACHE_RENEW_THRESHOLD_SEC = 300.0  # Renew if < 5 minutes left
_DAILY_HEADING_RE = re.compile(
    r"^##\s+(?:\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}(?:/\d{2,4})?)\b",
    re.MULTILINE,
)
_PROJECT_NAME_INVALID_RE = re.compile(r"[^A-Za-z0-9_-]+")


def sanitize_project_name(raw_name: str) -> str:
    """Normalize a project profile name into a safe directory name (letters, digits, _, -)."""
    cleaned = _PROJECT_NAME_INVALID_RE.sub("-", (raw_name or "").strip()).strip("-_")
    if not cleaned or cleaned in (".", "..") or cleaned.lower() == "default":
        return ""
    return cleaned[:48]


def list_project_profiles(base_context_dir: Path) -> list[str]:
    """Return sorted project profile names under `<context_dir>/projects/`."""
    projects_dir = base_context_dir / "projects"
    if not projects_dir.exists() or not projects_dir.is_dir():
        return []
    names: list[str] = []
    try:
        for child in sorted(projects_dir.iterdir()):
            if child.is_dir() and not child.name.startswith("."):
                names.append(child.name)
    except OSError:
        return []
    return names


def create_project_profile(base_context_dir: Path, raw_name: str) -> tuple[str, Path]:
    """Create `<context_dir>/projects/<name>/` with docs/, today_update.md, and glossary.txt."""
    name = sanitize_project_name(raw_name)
    if not name:
        raise ValueError("Tên dự án không hợp lệ (chỉ dùng chữ, số, '-' hoặc '_').")
    proj_dir = base_context_dir / "projects" / name
    (proj_dir / "docs").mkdir(parents=True, exist_ok=True)

    today_file = proj_dir / "today_update.md"
    if not today_file.exists():
        today_file.write_text(
            f"# Project: {name}\n"
            f"- Project: {name}\n"
            "- My role: \n"
            "- Notes: Write daily updates below under ## YYYY-MM-DD in concise English.\n",
            encoding="utf-8",
        )

    glossary_file = proj_dir / "glossary.txt"
    if not glossary_file.exists():
        glossary_file.write_text(
            f"# Project-specific terms for {name} (one per line)\n",
            encoding="utf-8",
        )
    return name, proj_dir


def prune_daily_log(content: str, max_days: int = 14) -> str:
    """Keep preamble + last `max_days` dated sections (`## YYYY-MM-DD` or `## DD/MM`) in today_update.md.

    If the file has no dated `## ` headings, returns the original content unchanged.
    """
    text = content.strip()
    if not text or max_days <= 0:
        return text

    matches = list(_DAILY_HEADING_RE.finditer(text))
    if len(matches) <= max_days:
        return text

    preamble = text[: matches[0].start()].strip()
    keep_start = matches[-max_days].start()
    kept_sections = text[keep_start:].strip()
    if preamble:
        return f"{preamble}\n\n{kept_sections}"
    return kept_sections


def append_daily_log_entry(
    file_path: Path,
    bullets: list[str],
    date_str: str,
    meeting_label: str = "",
) -> Path:
    """Append concise meeting summary bullets under `## YYYY-MM-DD` in today_update.md."""
    cleaned_bullets = [b.strip().lstrip("-*• ").strip() for b in bullets if b.strip()]
    if not cleaned_bullets:
        raise ValueError("No summary bullets to append.")

    file_path.parent.mkdir(parents=True, exist_ok=True)
    existing = file_path.read_text(encoding="utf-8", errors="replace").rstrip() if file_path.exists() else ""

    heading = f"## {date_str}"
    prefix = f"[{meeting_label}] " if meeting_label else ""
    bullet_block = "\n".join(f"- {prefix}{b}" for b in cleaned_bullets)

    # If the last dated heading in the file is already today's heading, append directly under it
    matches = list(_DAILY_HEADING_RE.finditer(existing))
    if matches and existing[matches[-1].start() :].splitlines()[0].strip().startswith(heading):
        updated = f"{existing}\n{bullet_block}\n"
    elif existing:
        updated = f"{existing}\n\n{heading}\n{bullet_block}\n"
    else:
        updated = f"{heading}\n{bullet_block}\n"

    file_path.write_text(updated, encoding="utf-8")
    return file_path


@dataclass
class LoadedContext:
    combined_text: str = ""
    file_names: list[str] = field(default_factory=list)
    glossary_terms: list[str] = field(default_factory=list)
    cache_name: str | None = None
    explicit_cache_used: bool = False
    cached_tokens: int = 0
    cache_created_mono: float = 0.0
    cache_expires_mono: float = 0.0

    @property
    def char_count(self) -> int:
        return len(self.combined_text)

    @property
    def doc_count(self) -> int:
        return len(self.file_names)

    @property
    def est_tokens(self) -> int:
        return max(0, self.char_count // 4)


def _snapshot_context_mtimes(context_dir: Path) -> dict[str, tuple[int, int]]:
    """Cheaply capture (mtime_ns, size) of today_update.md, glossary.txt, and docs/*."""
    snap: dict[str, tuple[int, int]] = {}
    for rel in ("today_update.md", "glossary.txt"):
        p = context_dir / rel
        if p.exists() and p.is_file():
            try:
                st = p.stat()
                snap[rel] = (st.st_mtime_ns, st.st_size)
            except OSError:
                pass

    docs_dir = context_dir / "docs"
    if docs_dir.exists() and docs_dir.is_dir():
        try:
            for file_path in sorted(docs_dir.iterdir()):
                if not file_path.is_file() or file_path.name.startswith("."):
                    continue
                if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    continue
                try:
                    st = file_path.stat()
                    snap[f"docs/{file_path.name}"] = (st.st_mtime_ns, st.st_size)
                except OSError:
                    pass
        except OSError:
            pass
    return snap


def _is_permanent_cache_error(exc: Exception) -> bool:
    """Distinguish permanent API/Free-Tier rejections from transient 503/network errors."""
    msg = str(exc).lower()
    permanent_markers = (
        "400",
        "403",
        "404",
        "permission",
        "not supported",
        "free tier",
        "invalid_argument",
        "minimum",
        "too small",
    )
    return any(m in msg for m in permanent_markers)


def _read_document_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".md", ".txt"}:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(p.strip() for p in pages if p.strip())
    return ""


def load_glossary(context_dir: Path) -> list[str]:
    glossary_path = context_dir / "glossary.txt"
    if not glossary_path.exists():
        return []
    terms: list[str] = []
    seen: set[str] = set()
    for raw_line in glossary_path.read_text(encoding="utf-8", errors="replace").splitlines():
        term = raw_line.strip()
        if not term or term.startswith("#"):
            continue
        lower = term.lower()
        if lower not in seen:
            seen.add(lower)
            terms.append(term)
    return terms


def load_context_documents(context_dir: Path, today_log_max_days: int = 14) -> tuple[str, list[str]]:
    """Read docs/* and today_update.md (always placed LAST as highest-priority source)."""
    sections: list[str] = []
    file_names: list[str] = []

    docs_dir = context_dir / "docs"
    if docs_dir.exists() and docs_dir.is_dir():
        for file_path in sorted(docs_dir.iterdir()):
            if not file_path.is_file() or file_path.name.startswith("."):
                continue
            if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            try:
                content = _read_document_text(file_path)
            except Exception as exc:
                logger.warning("Failed reading %s: %s", file_path, exc)
                continue
            if content:
                rel_name = f"docs/{file_path.name}"
                file_names.append(rel_name)
                sections.append(
                    f"=== FILE: {rel_name} (BACKGROUND DOC) ===\n{content}"
                )

    today_path = context_dir / "today_update.md"
    if today_path.exists() and today_path.is_file():
        raw_content = _read_document_text(today_path)
        content = prune_daily_log(raw_content, max_days=today_log_max_days)
        if content:
            file_names.append("today_update.md")
            sections.append(
                "=== SOURCE OF TRUTH: today_update.md "
                "(DAILY WORK LOG - HIGHEST PRIORITY; NEWER DATES OVERRIDE OLDER DATES) ===\n"
                f"{content}"
            )
    else:
        logger.info(
            "No context/today_update.md found (you can copy context/today_update.example.md)."
        )

    return "\n\n".join(sections), file_names


class ContextLoader:
    """Loads local meeting docs and lazily manages Gemini Explicit Context Cache (A1)."""

    def __init__(
        self,
        settings: Settings,
        client: genai.Client,
        usage_tracker: UsageTracker | None = None,
    ) -> None:
        self._settings = settings
        self._client = client
        self._usage_tracker = usage_tracker
        self._context = LoadedContext()
        self._file_mtimes: dict[str, tuple[int, int]] = {}
        self._cache_attempted = False
        self._cache_unavailable = False
        self._bg_cache_task: asyncio.Task[None] | None = None
        self._bg_orphan_task: asyncio.Task[None] | None = None

    @property
    def context(self) -> LoadedContext:
        return self._context

    def has_context_changed(self) -> bool:
        """Return True if any file in context/ (today_update.md, docs/*, glossary.txt) changed on disk."""
        return _snapshot_context_mtimes(self._settings.context_path) != self._file_mtimes

    async def ensure_fresh_before_suggest(self) -> bool:
        """Auto-reload context if files changed on disk since last load. Returns True if reloaded."""
        if not self.has_context_changed():
            return False
        logger.info("Detected change in context/ files; auto-reloading before Suggest...")
        await self.reload()
        return True

    async def cleanup_orphan_caches(self) -> int:
        """Delete leftover caches with our display_name from crashed/killed previous runs (A1)."""
        deleted = 0
        try:
            pager = await self._client.aio.caches.list()
            async for cache in pager:
                if getattr(cache, "display_name", None) == CACHE_DISPLAY_NAME and cache.name:
                    try:
                        await self._client.aio.caches.delete(name=cache.name)
                        deleted += 1
                        logger.info("Deleted orphan Gemini Context Cache: %s", cache.name)
                    except Exception as exc:
                        logger.debug("Could not delete orphan cache %s: %s", cache.name, exc)
        except Exception as exc:
            # Free Tier / unsupported endpoints may return 403/404 on caches.list — ignore cleanly
            logger.debug("Orphan cache scan skipped: %s", exc)
        return deleted

    async def load(
        self,
        cleanup_orphans: bool = True,
        background_orphan_cleanup: bool = False,
    ) -> LoadedContext:
        """Load context files from disk into RAM ONLY (A1: do NOT create remote cache at startup)."""
        await self.cleanup()
        if cleanup_orphans:
            if background_orphan_cleanup:
                self._bg_orphan_task = asyncio.create_task(
                    self.cleanup_orphan_caches(),
                    name="orphan-cache-cleanup",
                )
            else:
                await self.cleanup_orphan_caches()

        context_dir = self._settings.context_path
        self._file_mtimes = _snapshot_context_mtimes(context_dir)
        glossary_terms = load_glossary(context_dir)
        combined_text, file_names = load_context_documents(
            context_dir,
            today_log_max_days=self._settings.llm.today_log_max_days,
        )

        self._context = LoadedContext(
            combined_text=combined_text,
            file_names=file_names,
            glossary_terms=glossary_terms,
        )
        self._cache_attempted = False
        self._cache_unavailable = False
        logger.info(
            "Loaded %d doc(s) (%d chars, ~%d est. tokens, %d glossary terms). "
            "Context Cache will be created lazily on first Suggest.",
            self._context.doc_count,
            self._context.char_count,
            self._context.est_tokens,
            len(glossary_terms),
        )
        if self._context.est_tokens > 50_000:
            logger.warning(
                "Large meeting context detected (~%d tokens). Consider trimming large PDFs in context/docs/.",
                self._context.est_tokens,
            )
        return self._context

    def should_use_lazy_cache(self) -> bool:
        return (
            bool(self._context.combined_text)
            and self._context.char_count >= self._settings.llm.cache_min_chars
            and not self._cache_unavailable
        )

    def schedule_lazy_cache_creation(self) -> None:
        """Kick off background cache creation on first Advisor call so it doesn't delay first reply."""
        if not self.should_use_lazy_cache() or self._cache_attempted or self._context.cache_name:
            return
        self._cache_attempted = True
        self._bg_cache_task = asyncio.create_task(
            self._create_cache_now(), name="lazy-context-cache-create"
        )

    async def _create_cache_now(self) -> None:
        ctx = self._context
        if not ctx.combined_text:
            return
        ttl_sec = self._settings.llm.cache_ttl_sec
        try:
            cache = await self._client.aio.caches.create(
                model=self._settings.llm.advisor_model,
                config=types.CreateCachedContentConfig(
                    display_name=CACHE_DISPLAY_NAME,
                    system_instruction=build_advisor_system_prompt(),
                    contents=[
                        types.Content(
                            role="user",
                            parts=[types.Part.from_text(text=ctx.combined_text)],
                        )
                    ],
                    ttl=f"{ttl_sec}s",
                ),
            )
            now = time.monotonic()
            # Ensure context wasn't reloaded while we were creating cache
            if self._context is not ctx:
                if cache.name:
                    await self._client.aio.caches.delete(name=cache.name)
                return

            ctx.cache_name = cache.name
            ctx.explicit_cache_used = True
            ctx.cached_tokens = int(
                getattr(getattr(cache, "usage_metadata", None), "total_token_count", 0)
                or (ctx.char_count // 4)
            )
            ctx.cache_created_mono = now
            ctx.cache_expires_mono = now + ttl_sec
            logger.info(
                "Lazily created Gemini Context Cache: %s (%d tokens, ttl=%ds)",
                cache.name,
                ctx.cached_tokens,
                ttl_sec,
            )
        except Exception as exc:
            if _is_permanent_cache_error(exc):
                self._cache_unavailable = True
                logger.info(
                    "Explicit Context Cache unavailable (%s); continuing with stable inline prefix.",
                    exc,
                )
            else:
                # Transient error (503/timeout) -> allow retrying on a later Suggest
                self._cache_attempted = False
                logger.warning(
                    "Transient error creating Context Cache (%s); will retry on next Suggest.",
                    exc,
                )

    async def ensure_cache_fresh(self) -> str | None:
        """Return active cache name if ready (extending TTL if < 5 min left); else trigger lazy create."""
        ctx = self._context
        if not ctx.cache_name:
            self.schedule_lazy_cache_creation()
            return None

        now = time.monotonic()
        remaining = ctx.cache_expires_mono - now
        if remaining <= 0:
            # Expired — clear and trigger fresh lazy creation
            self._record_storage_and_clear_local(ctx)
            self._cache_attempted = False
            self.schedule_lazy_cache_creation()
            return None

        if remaining < CACHE_RENEW_THRESHOLD_SEC:
            ttl_sec = self._settings.llm.cache_ttl_sec
            try:
                await self._client.aio.caches.update(
                    name=ctx.cache_name,
                    config=types.UpdateCachedContentConfig(ttl=f"{ttl_sec}s"),
                )
                ctx.cache_expires_mono = now + ttl_sec
                logger.info("Extended Gemini Context Cache TTL by %ds: %s", ttl_sec, ctx.cache_name)
            except Exception as exc:
                logger.warning("Failed extending cache TTL (%s); falling back to inline.", exc)
                self._record_storage_and_clear_local(ctx)
                return None

        return ctx.cache_name

    def _record_storage_and_clear_local(self, ctx: LoadedContext) -> None:
        if ctx.cache_name and ctx.cache_created_mono > 0 and self._usage_tracker is not None:
            lived_sec = max(0.0, time.monotonic() - ctx.cache_created_mono)
            self._usage_tracker.add_cache_storage(ctx.cached_tokens, lived_sec)
        ctx.cache_name = None
        ctx.explicit_cache_used = False
        ctx.cache_created_mono = 0.0
        ctx.cache_expires_mono = 0.0

    async def invalidate_cache(self) -> None:
        """Drop active Gemini Context Cache (e.g. when switching Advisor model tier) without reloading docs."""
        if self._bg_cache_task and not self._bg_cache_task.done():
            self._bg_cache_task.cancel()
            try:
                await self._bg_cache_task
            except asyncio.CancelledError:
                pass
        self._bg_cache_task = None

        ctx = self._context
        cache_name = ctx.cache_name
        self._record_storage_and_clear_local(ctx)
        self._cache_attempted = False
        self._cache_unavailable = False
        if cache_name:
            try:
                await self._client.aio.caches.delete(name=cache_name)
                logger.info("Invalidated Gemini Context Cache after model switch: %s", cache_name)
            except Exception as exc:
                logger.debug("Ignoring cache delete error during model switch: %s", exc)

    async def reload(self) -> LoadedContext:
        logger.info("Reloading meeting context from %s...", self._settings.context_path)
        return await self.load(cleanup_orphans=False)

    async def set_project(self, project_name: str) -> LoadedContext:
        """Switch active project profile ('' for Default) and reload isolated project docs."""
        self._settings.active_project = project_name.strip()
        logger.info(
            "Switching context project -> %s (%s)",
            self._settings.active_project or "Default",
            self._settings.context_path,
        )
        return await self.reload()

    async def cleanup(self) -> None:
        for attr in ("_bg_cache_task", "_bg_orphan_task"):
            task = getattr(self, attr)
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            setattr(self, attr, None)

        ctx = self._context
        cache_name = ctx.cache_name
        self._record_storage_and_clear_local(ctx)
        self._cache_attempted = False
        if cache_name:
            try:
                await self._client.aio.caches.delete(name=cache_name)
                logger.info("Deleted Gemini Context Cache: %s", cache_name)
            except Exception as exc:
                logger.warning("Failed deleting Gemini Context Cache %s: %s", cache_name, exc)
