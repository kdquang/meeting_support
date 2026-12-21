"""Pre-meeting project document loader and Gemini Context Cache manager."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
from pathlib import Path

from google import genai
from google.genai import types
from pypdf import PdfReader

from src.config import Settings
from src.core.prompts import build_advisor_system_prompt

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf"}


@dataclass
class LoadedContext:
    combined_text: str = ""
    file_names: list[str] = field(default_factory=list)
    glossary_terms: list[str] = field(default_factory=list)
    cache_name: str | None = None
    explicit_cache_used: bool = False

    @property
    def char_count(self) -> int:
        return len(self.combined_text)

    @property
    def doc_count(self) -> int:
        return len(self.file_names)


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


def load_context_documents(context_dir: Path) -> tuple[str, list[str]]:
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
                    f"=== FILE: {rel_name} (TÀI LIỆU NỀN DỰ ÁN) ===\n{content}"
                )

    today_path = context_dir / "today_update.md"
    if today_path.exists() and today_path.is_file():
        content = _read_document_text(today_path)
        if content:
            file_names.append("today_update.md")
            sections.append(
                "=== SOURCE OF TRUTH: today_update.md "
                "(CẬP NHẬT MỚI NHẤT HÔM NAY - ƯU TIÊN CAO NHẤT KHI CÓ MÂU THUẪN) ===\n"
                f"{content}"
            )
    else:
        logger.info(
            "No context/today_update.md found (you can copy context/today_update.example.md)."
        )

    return "\n\n".join(sections), file_names


class ContextLoader:
    """Loads local meeting documents and optionally creates a Gemini Explicit Context Cache."""

    def __init__(self, settings: Settings, client: genai.Client) -> None:
        self._settings = settings
        self._client = client
        self._context = LoadedContext()

    @property
    def context(self) -> LoadedContext:
        return self._context

    async def load(self) -> LoadedContext:
        """Load context files from disk and attempt Explicit Context Cache creation."""
        await self.cleanup()

        context_dir = self._settings.context_path
        glossary_terms = load_glossary(context_dir)
        combined_text, file_names = load_context_documents(context_dir)

        loaded = LoadedContext(
            combined_text=combined_text,
            file_names=file_names,
            glossary_terms=glossary_terms,
        )

        if combined_text and len(combined_text) >= self._settings.llm.cache_min_chars:
            try:
                cache = await self._client.aio.caches.create(
                    model=self._settings.llm.advisor_model,
                    config=types.CreateCachedContentConfig(
                        display_name="teams-copilot-meeting-context",
                        system_instruction=build_advisor_system_prompt(),
                        contents=[
                            types.Content(
                                role="user",
                                parts=[types.Part.from_text(text=combined_text)],
                            )
                        ],
                        ttl=f"{self._settings.llm.cache_ttl_sec}s",
                    ),
                )
                loaded.cache_name = cache.name
                loaded.explicit_cache_used = True
                logger.info(
                    "Created Gemini Explicit Context Cache: %s (%d files, %d chars)",
                    cache.name,
                    loaded.doc_count,
                    loaded.char_count,
                )
            except Exception as exc:
                logger.info(
                    "Explicit Context Cache unavailable (%s); using stable inline prefix mode.",
                    exc,
                )
        else:
            logger.info(
                "Loaded %d doc(s) (%d chars, below explicit cache threshold %d) — using inline prefix mode.",
                loaded.doc_count,
                loaded.char_count,
                self._settings.llm.cache_min_chars,
            )

        self._context = loaded
        return loaded

    async def reload(self) -> LoadedContext:
        logger.info("Reloading meeting context from %s...", self._settings.context_path)
        return await self.load()

    async def cleanup(self) -> None:
        cache_name = self._context.cache_name
        self._context.cache_name = None
        self._context.explicit_cache_used = False
        if cache_name:
            try:
                await self._client.aio.caches.delete(name=cache_name)
                logger.info("Deleted Gemini Context Cache: %s", cache_name)
            except Exception as exc:
                logger.warning("Failed deleting Gemini Context Cache %s: %s", cache_name, exc)
