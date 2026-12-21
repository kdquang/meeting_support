#!/usr/bin/env python3
"""Register (or remove) Teams Copilot global keyboard shortcuts in Ubuntu GNOME via gsettings.

Usage:
    .venv/bin/python scripts/setup_ubuntu_shortcuts.py
    .venv/bin/python scripts/setup_ubuntu_shortcuts.py --remove
"""

from __future__ import annotations

import argparse
import ast
import subprocess
import sys

MEDIA_KEYS_SCHEMA = "org.gnome.settings-daemon.plugins.media-keys"
BASE_PATH = "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings"
ENTRY_SCHEMA = f"{MEDIA_KEYS_SCHEMA}.custom-keybinding"

SHORTCUTS = [
    {
        "slug": "teams-copilot-suggest",
        "name": "Teams Copilot: Goi y tra loi",
        "command": "curl -s -X POST --max-time 2 http://127.0.0.1:8765/suggest",
        "binding": "<Primary><Alt>space",
        "human": "Ctrl + Alt + Space",
    },
    {
        "slug": "teams-copilot-hide",
        "name": "Teams Copilot: An/Hien Overlay",
        "command": "curl -s -X POST --max-time 2 http://127.0.0.1:8765/toggle-hide",
        "binding": "<Primary><Alt>h",
        "human": "Ctrl + Alt + H",
    },
    {
        "slug": "teams-copilot-pause",
        "name": "Teams Copilot: Tam dung/Tiep tuc nghe",
        "command": "curl -s -X POST --max-time 2 http://127.0.0.1:8765/toggle-pause",
        "binding": "<Primary><Alt>p",
        "human": "Ctrl + Alt + P",
    },
]


def _run_gsettings(*args: str) -> str:
    proc = subprocess.run(
        ["gsettings", *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"gsettings {' '.join(args)} failed (code={proc.returncode}): {proc.stderr.strip()}"
        )
    return proc.stdout.strip()


def _parse_gvariant_str_list(raw: str) -> list[str]:
    cleaned = raw.strip()
    if cleaned.startswith("@as "):
        cleaned = cleaned[4:].strip()
    if cleaned in ("[]", ""):
        return []
    parsed = ast.literal_eval(cleaned)
    return [str(x) for x in parsed]


def _format_gvariant_str_list(items: list[str]) -> str:
    if not items:
        return "@as []"
    escaped = ", ".join(f"'{item}'" for item in items)
    return f"[{escaped}]"


def install_shortcuts() -> None:
    existing_raw = _run_gsettings("get", MEDIA_KEYS_SCHEMA, "custom-keybindings")
    paths = _parse_gvariant_str_list(existing_raw)

    for sc in SHORTCUTS:
        path = f"{BASE_PATH}/{sc['slug']}/"
        if path not in paths:
            paths.append(path)
        schema_path = f"{ENTRY_SCHEMA}:{path}"
        _run_gsettings("set", schema_path, "name", sc["name"])
        _run_gsettings("set", schema_path, "command", sc["command"])
        _run_gsettings("set", schema_path, "binding", sc["binding"])

    _run_gsettings("set", MEDIA_KEYS_SCHEMA, "custom-keybindings", _format_gvariant_str_list(paths))

    # Verify read-back
    verify_raw = _run_gsettings("get", MEDIA_KEYS_SCHEMA, "custom-keybindings")
    verified_paths = _parse_gvariant_str_list(verify_raw)
    for sc in SHORTCUTS:
        path = f"{BASE_PATH}/{sc['slug']}/"
        if path not in verified_paths:
            raise RuntimeError(f"Verification failed: {path} not persisted in GNOME dconf!")
        binding = _run_gsettings("get", f"{ENTRY_SCHEMA}:{path}", "binding").strip("'")
        print(f"  [OK] {sc['human']:<20} -> {sc['name']} ({binding})")


def remove_shortcuts() -> None:
    existing_raw = _run_gsettings("get", MEDIA_KEYS_SCHEMA, "custom-keybindings")
    paths = _parse_gvariant_str_list(existing_raw)
    target_paths = {f"{BASE_PATH}/{sc['slug']}/" for sc in SHORTCUTS}

    new_paths = [p for p in paths if p not in target_paths]
    _run_gsettings(
        "set", MEDIA_KEYS_SCHEMA, "custom-keybindings", _format_gvariant_str_list(new_paths)
    )
    for path in target_paths:
        schema_path = f"{ENTRY_SCHEMA}:{path}"
        for key in ("name", "command", "binding"):
            _run_gsettings("reset", schema_path, key)
    print("Removed all Teams Copilot GNOME shortcuts cleanly.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Setup GNOME global shortcuts for Teams Copilot")
    parser.add_argument("--remove", action="store_true", help="Remove Teams Copilot shortcuts")
    args = parser.parse_args()

    try:
        if args.remove:
            remove_shortcuts()
        else:
            print("Registering Teams Copilot GNOME global shortcuts...")
            install_shortcuts()
            print("\nDone! Shortcuts are active immediately in GNOME.")
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
