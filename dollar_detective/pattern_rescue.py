"""Rescue user patterns that older versions saved into the app's install folder.

Up to v1.17.0, "New Library…" created the folder inside the bundled (install)
patterns/ tree, and saving a pattern into a named library -- or into "core",
which the New Pattern library list could default to -- wrote it there too. The
Windows installer wipes that tree on every update, so those patterns would be
lost.

Two sources are rescued into the writable per-user patterns tree:

* the installer's stash -- the v1.18+ installer moves the previous install's
  bundled patterns/ into ``<app>/pattern_rescue/<n>/`` before replacing it;
* the live bundle itself (a portable / non-installer copy, or macOS), for
  folders that are not a shipped library.

What counts as the user's:

* a whole folder that is not a built-in library -> copied as that library;
* a ``user`` folder -> into the flat user folder;
* inside a built-in library folder (core, …), a .lua that is neither in the
  current bundle nor in ``patterns/shipped_history.json`` -> into the flat user
  folder, with its sibling DataFile.

Copies never overwrite an existing file. The caller removes a source only when
every copy succeeded.
"""
from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

# Folders under patterns/ that are not pattern libraries.
NON_LIBRARY_DIRS = frozenset({"lib", "data", "__pycache__"})
# Built-in library folders, current and retired.
BUILTIN_LIBRARIES = frozenset({"core", "Nicks", "Essentials", "The Green Guide"})

_DATAFILE_RX = re.compile(r"^\s*DataFile:\s*(.+?)\s*$", re.MULTILINE)


@dataclass
class RescueReport:
    libraries: list = field(default_factory=list)   # library folder names copied
    files: list = field(default_factory=list)       # destination paths written
    loose_lua: list = field(default_factory=list)   # rescued .lua from built-in dirs (dest paths)
    errors: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def __bool__(self) -> bool:
        return bool(self.files)


def load_shipped_history(bundle_patterns_dir: Path) -> set:
    """Names of every .lua that has ever shipped in a built-in library."""
    try:
        data = json.loads((Path(bundle_patterns_dir) / "shipped_history.json")
                          .read_text(encoding="utf-8"))
        return set(data.get("lua_files", []))
    except Exception:
        return set()


def _copy_new(src: Path, dest: Path, report: RescueReport) -> None:
    """Copy src -> dest unless dest exists (never overwrite the user's copy)."""
    if dest.exists():
        return
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        report.files.append(dest)
    except Exception as e:
        report.errors.append(f"{src}: {e}")


def _copy_tree(src_dir: Path, dest_dir: Path, report: RescueReport) -> None:
    for p in sorted(src_dir.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            _copy_new(p, dest_dir / p.relative_to(src_dir), report)


def _sibling_data_file(lua: Path) -> Path | None:
    """The .lua's DataFile when it is a sibling (not the shared data/ folder)."""
    try:
        m = _DATAFILE_RX.search(lua.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return None
    if not m:
        return None
    ref = m.group(1).strip().replace("\\", "/")
    if ref.startswith("data/"):
        return None
    p = lua.parent / Path(ref).name
    return p if p.is_file() else None


def rescue_from(source_root: Path, *, bundle_patterns_dir: Path,
                user_root: Path, user_flat_dir: Path,
                history: set, whole_libraries_only: bool = False) -> RescueReport:
    """Copy the user's patterns found under source_root (a patterns/ tree) into
    the per-user tree. With whole_libraries_only (the live bundle), built-in
    folders are left alone entirely -- every file in them shipped with this
    build."""
    report = RescueReport()
    source_root = Path(source_root)
    if not source_root.is_dir():
        return report
    bundle = Path(bundle_patterns_dir)
    for d in sorted(source_root.iterdir()):
        if not d.is_dir() or d.name in NON_LIBRARY_DIRS:
            continue
        if d.name == "user":
            before = len(report.files)
            _copy_tree(d, user_flat_dir, report)
            if len(report.files) > before:
                report.libraries.append("user")
            continue
        builtin = d.name in BUILTIN_LIBRARIES or (
            not whole_libraries_only and (bundle / d.name).is_dir())
        if not builtin:
            before = len(report.files)
            _copy_tree(d, user_root / d.name, report)
            if len(report.files) > before:
                report.libraries.append(d.name)
            continue
        if whole_libraries_only:
            continue
        shipped_now = {p.name for p in (bundle / d.name).glob("*.lua")}
        for lua in sorted(d.glob("*.lua")):
            if lua.name in shipped_now or lua.name in history:
                continue
            before = len(report.files)
            _copy_new(lua, user_flat_dir / lua.name, report)
            if len(report.files) > before:
                report.loose_lua.append(user_flat_dir / lua.name)
            data = _sibling_data_file(lua)
            if data is not None:
                _copy_new(data, user_flat_dir / data.name, report)
    return report


def remove_source(path: Path) -> bool:
    try:
        shutil.rmtree(path)
        return True
    except Exception:
        return False
