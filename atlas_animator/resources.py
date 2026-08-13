"""Resolves paths to bundled non-code assets (currently just the app icon)
so they work identically in two very different run modes:

* dev / `python run_app.py` -- assets live on disk relative to the repo
  root, one level above this package.
* frozen PyInstaller build -- everything named in the spec's `datas` gets
  unpacked into a temp dir at startup, whose path PyInstaller exposes as
  `sys._MEIPASS`. Assets are *not* next to the .exe on disk in this mode.

Anything that needs an asset (currently: main.py setting the window/app
icon) should go through resource_path() rather than hard-coding a relative
path, so it keeps working under both.
"""
from __future__ import annotations

import sys
from pathlib import Path


def resource_path(*parts: str) -> Path:
    if hasattr(sys, "_MEIPASS"):
        base = Path(sys._MEIPASS)  # type: ignore[attr-defined]
    else:
        base = Path(__file__).resolve().parent.parent
    return base.joinpath(*parts)


def icon_path() -> Path:
    return resource_path("assets", "icon.ico")
