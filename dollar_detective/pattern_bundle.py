"""Pattern bundle export/import.

Pack one or more patterns -- together with any external data files they declare
via a ``DataFile:`` header (e.g. the ZIP-code or low-run CSV) -- into a single
shareable ``.ddpat`` file (a zip), and unpack them into the writable user
patterns directory so they can be shared between collectors.

Bundle layout (zip):
    manifest.json
    patterns/<file>.lua
    data/<datafile basename>      (only for patterns that declare a DataFile)

The manifest records, per pattern, the .lua arcname and the data-file arcname (if
any). On import each .lua goes into a user-side library and its data file is
written alongside it (a sibling); the pattern's ``DataFile:`` header is normalized
to the bare filename so it resolves next to the .lua regardless of how it was
declared in the source install.
"""

from __future__ import annotations

import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path

try:
    from dollar_detective.version import __version__
except Exception:  # pragma: no cover - version is always present in the app
    __version__ = "?"

BUNDLE_FORMAT = "dollar-detective-pattern-bundle"
BUNDLE_VERSION = 1
BUNDLE_EXT = ".ddpat"


def _resolve_data_file(engine, info) -> Path | None:
    """Absolute path to a pattern's DataFile, or None if it has none / is missing.

    Mirrors the engine's own resolution: a ``data/...`` path looks under
    ``patterns/data/``; anything else is a sibling of the .lua file."""
    df = (getattr(info, "data_file", "") or "").strip()
    if not df:
        return None
    if df.startswith("data/"):
        p = engine.patterns_dir / df
    else:
        p = Path(info.file_path).parent / df
    return p if p.exists() else None


def export_bundle(engine, pattern_names, out_path, pattern_labels=None,
                  library_name=None, pattern_aka=None) -> dict:
    """Write the named patterns (and their data files) to a ``.ddpat`` bundle.

    ``pattern_labels`` (optional) is a ``{name: custom_label}`` map of the user's
    display-label overrides; entries for the exported patterns are stored in the
    manifest so relabeling travels with the patterns.

    ``pattern_aka`` (optional) is a ``{name: [aliases]}`` map of the user's added
    search aliases (the settings-layer override, distinct from a pattern's built-in
    AKA header); entries for the exported patterns travel in the manifest too.

    ``library_name`` (optional) records the add-on library this bundle should
    import as (so it lands in its own named group, not the flat "user" folder);
    stored in the manifest as ``library``.

    Returns a summary dict: count, data_files, missing_data (list of
    (pattern, declared_datafile) whose file couldn't be found), labels, path."""
    out_path = Path(out_path)
    entries = []
    missing_data = []
    used_lua_names: set[str] = set()
    used_data_names: set[str] = set()

    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        for name in pattern_names:
            info = engine.lua_patterns.get(name)
            if info is None:
                continue
            lua_path = Path(info.file_path)
            if not lua_path.exists():
                continue

            # Unique arcname for the .lua (avoid clobbering same-named files).
            arc = lua_path.name
            stem, ext = lua_path.stem, lua_path.suffix
            i = 1
            while arc in used_lua_names:
                arc = f"{stem}_{i}{ext}"
                i += 1
            used_lua_names.add(arc)

            data_arc = None
            data_name = None
            declared = (getattr(info, "data_file", "") or "").strip()
            df_abs = _resolve_data_file(engine, info)
            if declared and df_abs is None:
                missing_data.append((name, declared))
            if df_abs is not None:
                data_name = df_abs.name
                if data_name not in used_data_names:
                    z.write(df_abs, f"data/{data_name}")
                    used_data_names.add(data_name)
                data_arc = f"data/{data_name}"

            z.write(lua_path, f"patterns/{arc}")
            entries.append({
                "name": name,
                "display_name": getattr(info, "display_name", "") or "",
                "library": getattr(info, "library", "user"),
                "file": f"patterns/{arc}",
                "data_file": data_arc,
                "data_file_name": data_name,
            })

        # Carry display-label overrides for the exported patterns only.
        exported_names = {e["name"] for e in entries}
        labels = {}
        if pattern_labels:
            labels = {n: lbl for n, lbl in pattern_labels.items()
                      if n in exported_names and lbl}

        # Carry user-added aliases for the exported patterns only.
        aka = {}
        if pattern_aka:
            aka = {n: list(v) for n, v in pattern_aka.items()
                   if n in exported_names and v}

        manifest = {
            "format": BUNDLE_FORMAT,
            "version": BUNDLE_VERSION,
            "app_version": __version__,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "patterns": entries,
            "pattern_labels": labels,
            "pattern_aka": aka,
        }
        if library_name:
            manifest["library"] = library_name
        z.writestr("manifest.json", json.dumps(manifest, indent=2))

    return {
        "count": len(entries),
        "data_files": len(used_data_names),
        "missing_data": missing_data,
        "labels": len(labels),
        "aka": len(aka),
        "path": str(out_path),
    }


def read_manifest(bundle_path) -> dict:
    """Read + validate a bundle's manifest. Raises ValueError if it isn't one."""
    with zipfile.ZipFile(bundle_path, "r") as z:
        try:
            manifest = json.loads(z.read("manifest.json"))
        except KeyError:
            raise ValueError("Not a valid pattern file (no manifest.json).")
        except Exception as e:
            raise ValueError(f"Could not read the bundle: {e}")
    if not isinstance(manifest, dict) or manifest.get("format") != BUNDLE_FORMAT:
        raise ValueError("That doesn't look like a Dollar Detective pattern file.")
    return manifest


def bundle_collisions(engine, manifest) -> list[str]:
    """Names in the manifest that already exist in the engine."""
    return [e.get("name", "") for e in manifest.get("patterns", [])
            if e.get("file") and e.get("name", "") in engine.lua_patterns]


def is_builtin(engine, name: str) -> bool:
    """True if ``name`` is a pattern that ships with the app. Those can't be
    replaced by an import: the built-in always wins a name clash."""
    info = engine.lua_patterns.get(name)
    return info is not None and info.library in engine.shipped_library_names()


def suggest_free_name(engine, name: str) -> str:
    """``name`` with the first free _2, _3, ... suffix."""
    i = 2
    while f"{name}_{i}" in engine.lua_patterns:
        i += 1
    return f"{name}_{i}"


def _free_path(folder: Path, filename: str) -> Path:
    """``folder/filename``, with _2, _3, ... added if that file already exists."""
    p = folder / filename
    stem, ext, i = p.stem, p.suffix, 2
    while p.exists():
        p = folder / f"{stem}_{i}{ext}"
        i += 1
    return p


def _data_target(engine, folder: Path, filename: str, content: bytes, replacing) -> Path:
    """Where to write an imported data file in ``folder`` without changing a file
    another pattern uses. ``replacing`` is the pattern being replaced (or None):
    its own data file may be overwritten, but only if no other pattern shares it."""
    p = folder / filename
    if not p.exists() or p.read_bytes() == content:
        return p

    def uses(info) -> bool:
        return (Path(info.file_path).parent == folder
                and Path(info.data_file or "").name.lower() == filename.lower())

    others = list(engine.lua_patterns.values()) + list(engine.shadowed_patterns)
    if (replacing is not None and uses(replacing)
            and not any(uses(i) for i in others if i is not replacing)):
        return p
    return _free_path(folder, filename)


def _sanitize_library_name(name: str) -> str:
    """A safe folder name for an add-on library (no path separators/reserved chars)."""
    name = re.sub(r'[\\/:*?"<>|]', '', name or '').strip().strip('.')
    return name or "Imported"


def _avoid_reserved_library(engine, lib: str) -> str:
    """Never import into a reserved/built-in folder (lib, data, core, ...): a
    bundle named "lib" could otherwise overwrite helpers.lua when the patterns
    tree is writable (running from source). Case-insensitive, for Windows."""
    reserved = {n.lower() for n in getattr(engine, "_NON_LIBRARY_DIRS", ())}
    try:
        reserved |= {n.lower() for n in engine.shipped_library_names()}
    except Exception:
        pass
    return f"{lib} (imported)" if lib.lower() in reserved else lib


def import_bundle(engine, bundle_path, overwrite=False, library_name=None,
                  rename=None) -> dict:
    """Add a .ddpat file's pattern(s) and data files to the user's patterns.

    New patterns: a single-pattern file goes into the flat "user" library. A file
    holding several (older exports) gets its own named add-on library, so it shows
    as one group and can be removed as one. The name is, in order: the explicit
    ``library_name`` argument, the manifest's ``library`` field, or the filename.

    Patterns that already exist (by name): skipped unless ``overwrite`` is True,
    which replaces the existing file where it is. A built-in pattern can't be
    replaced; it is reported in ``builtin`` unless ``rename`` ({name: new name})
    gives the incoming one a different name.

    Calls ``engine.reload()`` at the end. Returns a summary dict: imported (final
    names), skipped, builtin, errors, data_files, library, pattern_labels,
    pattern_aka. ``library`` is where the last imported pattern went."""
    manifest = read_manifest(bundle_path)

    rename = rename or {}
    named = library_name or manifest.get("library")
    if not named and len(manifest.get("patterns", [])) == 1:
        lib = "user"
        dest = Path(engine.user_patterns_dir)
    else:
        lib = _avoid_reserved_library(engine, _sanitize_library_name(
            named or Path(bundle_path).stem))
        dest = (Path(engine.user_patterns_dir) if lib == "user"
                else Path(engine.user_libraries_root()) / lib)

    imported, skipped, builtin, errors = [], [], [], []
    original_name: dict[str, str] = {}   # final name -> name in the file
    landed_in = lib
    data_written: set[str] = set()
    # Catalog collision handling: this library's recipient-local prefix, plus the
    # SKUs already in use here so a sender's SKU is kept when free and re-stamped
    # only on a real clash.
    try:
        lib_prefix = engine._library_prefix(lib)
    except Exception:
        lib_prefix = "U"
    try:
        used = engine._existing_catalog_skus()
    except Exception:
        used = set()

    with zipfile.ZipFile(bundle_path, "r") as z:
        names_in_zip = set(z.namelist())
        for entry in manifest.get("patterns", []):
            name = entry.get("name", "")
            lua_arc = entry.get("file", "")
            if not lua_arc or lua_arc not in names_in_zip:
                errors.append(f"{name or lua_arc}: missing from bundle")
                continue
            lua_basename = Path(lua_arc).name  # basename only: no path traversal
            script = z.read(lua_arc).decode("utf-8", errors="replace")

            # The engine goes by the name inside the script, so the manifest must
            # agree with it or we'd replace (or report) the wrong pattern.
            inside = engine._parse_lua_metadata(script).get("pattern")
            if inside and name and inside != name:
                errors.append(f"{name}: the pattern inside is named {inside}")
                continue

            new_name = rename.get(name)
            if new_name and new_name != name:
                if new_name in engine.lua_patterns or new_name in imported:
                    errors.append(f"{new_name}: that name is already taken")
                    continue
                script = re.sub(r"(?m)^(\s*(?:--\s*)?Pattern:[ \t]*).*$",
                                lambda mm: mm.group(1) + new_name, script, count=1)
                lua_basename = re.sub(r"[^a-z0-9_-]+", "_", new_name.lower()) + ".lua"
                original_name[new_name] = name
                name = new_name

            existing = engine.lua_patterns.get(name)
            if existing is not None and is_builtin(engine, name):
                builtin.append(name)
                continue
            if existing is not None and not overwrite:
                skipped.append(name)
                continue

            if existing is not None:
                # Replace it where it is. A second copy elsewhere would clash on
                # the name, and load order would decide which one is active.
                target = Path(existing.file_path)
                into = existing.library
            else:
                target = _free_path(dest, lua_basename)
                into = lib

            # Data file (if any): write it as a sibling and normalize the header.
            data_arc = entry.get("data_file")
            data_target, data_bytes = None, b""
            if data_arc and data_arc in names_in_zip:
                data_bytes = z.read(data_arc)
                data_target = _data_target(engine, target.parent, Path(data_arc).name,
                                           data_bytes, existing)
                data_basename = data_target.name
                script = re.sub(
                    r'(?im)^(\s*DataFile:\s*).*$',
                    lambda mm: mm.group(1) + data_basename, script)
            elif data_arc:
                errors.append(f"{name}: data file missing from bundle")

            # Catalog SKU: keep the sender's when it's free on this machine; on a
            # clash (or none) re-stamp under this library's prefix. Overwriting an
            # existing pattern keeps that pattern's current recipient SKU (stable).
            try:
                existing_info = existing
                cur_sku = (getattr(existing_info, "catalog", "") or "").strip() \
                    if existing_info else ""
                m_sku = re.search(r"(?im)^\s*Catalog:\s*(\S+)\s*$", script)
                incoming = m_sku.group(1).strip() if m_sku else ""
                if cur_sku:
                    sku = cur_sku
                elif incoming and incoming not in used:
                    sku = incoming
                else:
                    sku = engine._next_sku(lib_prefix, used)
                if sku and sku != incoming:
                    script = engine.restamp_catalog_text(script, sku)
                if sku:
                    used.add(sku)
            except Exception:
                pass

            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                if data_target is not None:
                    data_target.write_bytes(data_bytes)
                    data_written.add(str(data_target))
                target.write_text(script, encoding="utf-8")
                imported.append(name)
                landed_in = into
            except Exception as e:
                errors.append(f"{name}: {e}")

    engine.reload()
    # Labels from the manifest, but only for patterns we actually imported.
    manifest_labels = manifest.get("pattern_labels", {}) or {}
    in_file = {n: original_name.get(n, n) for n in imported}
    imported_labels = {n: manifest_labels[o] for n, o in in_file.items()
                       if manifest_labels.get(o)}
    # User-added aliases from the manifest, likewise only for imported patterns.
    manifest_aka = manifest.get("pattern_aka", {}) or {}
    imported_aka = {n: list(manifest_aka[o]) for n, o in in_file.items()
                    if manifest_aka.get(o)}
    return {
        "imported": imported,
        "skipped": skipped,
        "builtin": builtin,
        "errors": errors,
        "data_files": len(data_written),
        "pattern_labels": imported_labels,
        "pattern_aka": imported_aka,
        "library": landed_in,
    }
