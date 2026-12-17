"""
Pattern Engine v3 - Lua-Only Pattern System

All patterns are defined in Lua scripts under the patterns/ directory.
This is the single source of truth for pattern detection.

Script patterns provide rich visualization with custom highlights and connectors.
"""

import re
import sys
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple, TYPE_CHECKING
from dataclasses import dataclass, field

from dollar_detective.pattern_sandbox import PatternSandbox, create_context, LuaExecutionResult

if TYPE_CHECKING:
    from dollar_detective.settings_manager import SettingsManager


_PER_96M_RE = re.compile(r"([\d,]+)\s*per\s*96M", re.IGNORECASE)


def parse_per_96m(odds: str) -> Optional[int]:
    """Extract the integer 'N per 96M' count from an Odds: header string like
    '1 in 10,000 (9,600 per 96M)'. Returns None when no count is present (the
    pattern has no computed odds yet). This is the numeric rarity used to order
    matched patterns within a tier -- smaller = rarer. Kept in sync with
    rarity_estimate.odds_string, which writes the '(N per 96M)' suffix."""
    if not odds:
        return None
    m = _PER_96M_RE.search(odds)
    if not m:
        return None
    try:
        return int(m.group(1).replace(",", ""))
    except ValueError:
        return None


_PRICE_LOW_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _parse_price_low(s) -> Optional[float]:
    """Fallback low-end price parser, used only if a vendored pattern_prices is
    too old to provide parse_price_number. "$20-$100" -> 20.0, "$50" -> 50.0."""
    if not s:
        return None
    m = _PRICE_LOW_RE.search(str(s))
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


@dataclass
class PatternMatch:
    """Result of a pattern match."""
    name: str
    description: str
    tier: int


@dataclass
class PatternMatchV3(PatternMatch):
    """Extended pattern match with visualization data."""
    highlights: list = field(default_factory=list)
    connectors: list = field(default_factory=list)
    group_boxes: list = field(default_factory=list)  # Boxes spanning multiple digits
    message: str = ""
    source: str = "lua"
    per_96m: Optional[int] = None  # Numeric rarity (count per 96M) from the Odds:
                                   # header, for tier->odds->name sorting. None
                                   # when the pattern has no computed odds yet.


@dataclass
class LuaPatternInfo:
    """Information about a loaded Lua pattern."""
    name: str
    description: str
    tier: int
    script: str
    file_path: Path
    library: str = "user"         # Library name (directory under patterns/)
    enabled: bool = True
    display_name: str = ""        # User-friendly name for GUI (falls back to name if empty)
    aka: list = field(default_factory=list)  # Searchable aliases (header "AKA: a, b, c").
                                  # Presentation only -- never an identity key; `name`
                                  # stays the stable id. Entries that merely restate the
                                  # name/display_name are dropped at parse (see _dedup_aka).
    examples: list = field(default_factory=list)
    odds: str = ""
    per_96m: Optional[int] = None  # Numeric rarity parsed from `odds` (count per
                                   # 96M); None if no computed odds. Sort key.
    price: str = ""
    data_file: str = ""           # Relative path to external data file (CSV/JSON)
    data: Any = None              # Loaded data (list of dicts for CSV, any for JSON)
    data_by_key: dict = None      # Dict keyed by first column (CSV only)
    list_mode: str = ""           # "exact"/"contains" if created by save_list_pattern
                                  # (header "ListMode:"); lets Edit reopen the list editor
    catalog: str = ""             # Shipped catalog SKU (e.g. "C-004"), set from the
                                  # header "Catalog:" line. Stable identifier; the
                                  # rarity RANK is derived separately, not this.
    book_ref: str = ""            # legacy reference field (unused; kept for compat)
    flippable: bool = False       # True => the overlay is meaningful drawn 180-flipped
                                  # (flippers/rotators). Serial Lookup then also shows
                                  # a rotated-180 copy. Header "Flippable: true".
    name_collision: bool = False  # True => this pattern's internal name clashes
                                  # with an already-loaded (winning) pattern, so it
                                  # was set aside inactive instead of overriding it.
    collision_with: str = ""      # Library of the winning pattern it clashed with.
    show_overlay: bool = True     # False => hide from the serial-overlay picker
                                  # (Overlay: none in the header). For patterns
                                  # whose match has nothing useful to draw on the
                                  # digits (STAR, SEAL_SHIFT, low-run, ...).


class PatternEngineV3:
    """
    Lua-only pattern engine.

    Usage:
        engine = PatternEngineV3()
        matches = engine.classify("A12344321B")
        highlights = engine.get_digit_highlights("A12344321B", ["RADAR"])
    """

    def __init__(self, patterns_dir: Path = None):
        """
        Initialize the pattern engine.

        Args:
            patterns_dir: Path to patterns/ directory (default: auto-detect)
        """
        # Base directory (repo root when running from source, bundle data dir
        # when frozen by PyInstaller).
        from dollar_detective.resource_path import app_base
        base_dir = app_base()

        # Settings manager (lazy loaded)
        self._settings: Optional['SettingsManager'] = None

        # Set up patterns directory
        if patterns_dir is None:
            self.patterns_dir = base_dir / "patterns"
        else:
            self.patterns_dir = Path(patterns_dir)

        # Initialize Lua sandbox
        self.sandbox = PatternSandbox()
        self._load_helpers()

        # User patterns must be writable. When frozen the bundle is read-only,
        # so user patterns live in the writable per-user data dir instead of the
        # (bundled) patterns/ tree. Set before loading so they get picked up.
        import sys
        if getattr(sys, "frozen", False):
            from dollar_detective.resource_path import user_data_dir
            self.user_patterns_dir = user_data_dir() / "patterns" / "user"
            try:
                self.user_patterns_dir.mkdir(parents=True, exist_ok=True)
            except Exception:
                pass
        else:
            self.user_patterns_dir = self.patterns_dir / "user"

        # Pull back any user patterns an older version saved into the install
        # folder (which the installer wipes) before loading. Frozen only.
        self._rescued_files: List[Path] = []
        if getattr(sys, "frozen", False):
            self._rescue_stray_user_patterns()

        # Load Lua patterns
        self.lua_patterns: Dict[str, LuaPatternInfo] = {}
        # Patterns whose internal name collided with an already-loaded one (the
        # first-loaded wins, so built-ins beat a user duplicate). Kept here,
        # inactive, so the UI can flag them for the user to rename/move/delete.
        self.shadowed_patterns: List[LuaPatternInfo] = []
        self._load_lua_patterns()

        # Optional per-user price overrides keyed by catalog SKU (see
        # pattern_prices). Empty when no prices CSV exists -> header prices used.
        # {sku: {"display": str, "circ": float|None, "unc": float|None}}
        self.price_overrides: Dict[str, dict] = {}
        self.reload_price_overrides()

        if self._rescued_files:
            self._restamp_rescued_catalogs()

    @property
    def settings(self) -> Optional['SettingsManager']:
        """Lazy-load settings manager."""
        if self._settings is None:
            try:
                from dollar_detective.settings_manager import get_settings
                self._settings = get_settings()
            except ImportError:
                self._settings = None
        return self._settings

    def _load_helpers(self):
        """Load helper functions into sandbox."""
        helpers_path = self.patterns_dir / "lib" / "helpers.lua"
        if helpers_path.exists():
            with open(helpers_path, 'r', encoding='utf-8') as f:
                helpers_code = f.read()
            self.sandbox.load_helpers(helpers_code)

    def _load_shipped_enabled(self):
        """Internal pattern names that make up the shipped default set (whitelist).

        Read from patterns/shipped_enabled.json (the curated core from Ed's review).
        When present, any pattern NOT in this list ships DISABLED by default; the
        .lua files stay in place so they remain re-enableable and importable. A
        user's explicit on/off in settings always overrides this default. If the
        file is missing/empty, no whitelist is applied (every pattern defaults on).
        """
        import json
        path = self.patterns_dir / "shipped_enabled.json"
        try:
            if path.exists():
                with open(path, 'r', encoding='utf-8') as f:
                    return set(json.load(f))
        except Exception:
            pass
        return set()

    def _load_lua_patterns(self):
        """Load all Lua pattern scripts from all library directories."""
        self.lua_patterns.clear()
        self.shadowed_patterns.clear()

        # Skip these directories (not pattern libraries)
        skip_dirs = {'lib', 'data', '__pycache__'}

        # Curated shipped set (whitelist). Patterns not in it ship disabled by
        # default; the files remain for re-enable/import.
        self._shipped_enabled = self._load_shipped_enabled()

        # Scan all subdirectories under patterns/
        if self.patterns_dir.exists():
            for subdir in sorted(self.patterns_dir.iterdir()):
                if not subdir.is_dir() or subdir.name in skip_dirs:
                    continue

                library_name = subdir.name

                for lua_file in subdir.glob("*.lua"):
                    self._load_lua_pattern(lua_file, library=library_name)

        # Also load patterns from the writable user-data tree when it's separate
        # from the bundled tree (frozen build): the flat "user" folder (personal
        # saved patterns) PLUS any NAMED add-on libraries imported from a bundle
        # (e.g. "Green Guide"), each scanned as its own library so it shows as its
        # own group and can be removed as a group. Loaded after the bundle, so a
        # user-side pattern overrides a bundled one of the same internal name.
        user_root = self.user_libraries_root()
        if user_root and user_root != self.patterns_dir and user_root.exists():
            for subdir in sorted(user_root.iterdir()):
                if not subdir.is_dir() or subdir.name in skip_dirs:
                    continue
                for lua_file in subdir.glob("*.lua"):
                    self._load_lua_pattern(lua_file, library=subdir.name)

    def user_libraries_root(self) -> Optional[Path]:
        """Writable dir holding user-side libraries — the flat 'user' folder plus
        named add-on libraries imported from bundles. In a frozen build this is
        user_data_dir/patterns (separate from the read-only bundle); from source
        it's the repo patterns/ tree (already scanned above), returned so import
        still has a destination."""
        if self.user_patterns_dir != self.patterns_dir / "user":
            return self.user_patterns_dir.parent
        return self.patterns_dir

    def removable_libraries(self) -> List[str]:
        """Named add-on libraries the user may remove (imported bundles): folders
        under the user-libraries root, excluding 'user', helper dirs, and any
        bundled (shipped, read-only) library."""
        root = self.user_libraries_root()
        if not root or not root.exists():
            return []
        skip = set(self._NON_LIBRARY_DIRS) | {'user'} | self.shipped_library_names()
        return sorted(d.name for d in root.iterdir()
                      if d.is_dir() and d.name not in skip)

    def remove_library(self, library_name: str) -> bool:
        """Delete an imported add-on library folder, then reload. Only a user-side,
        non-bundled library can be removed (guards against deleting shipped ones).
        Returns True if it was removed."""
        if library_name not in self.removable_libraries():
            return False
        import shutil
        try:
            shutil.rmtree(self.user_libraries_root() / library_name)
        except Exception:
            return False
        self.reload()
        return True

    # Curated libraries that ship with the app -- their patterns are read-only to
    # the move feature (a user can't move them out, and nothing can move into
    # them). Everything else (the flat 'user' folder + imported/created add-on
    # libraries) is user-side and movable.
    SHIPPED_LIBRARIES = frozenset({'core', 'Nicks', 'Essentials'})
    _NON_LIBRARY_DIRS = frozenset({'lib', 'data', '__pycache__'})

    def shipped_library_names(self) -> set:
        """Read-only built-in libraries: the curated set, plus (when the bundle is
        a separate read-only tree, i.e. frozen) every library folder in it."""
        names = set(self.SHIPPED_LIBRARIES)
        root = self.user_libraries_root()
        if root != self.patterns_dir and self.patterns_dir.exists():
            names |= {p.name for p in self.patterns_dir.iterdir()
                      if p.is_dir() and p.name not in self._NON_LIBRARY_DIRS
                      and p.name != 'user'}
        return names

    def library_dir(self, library: str) -> Path:
        """Writable folder for a user-side library ('user' = the flat personal
        folder). Raises ValueError for a built-in library or a bad name -- user
        patterns must never be written into the (read-only, wiped-on-update)
        bundle."""
        library = (library or "user").strip()
        if library == "user":
            return self.user_patterns_dir
        if (not library or library in self._NON_LIBRARY_DIRS
                or library in self.shipped_library_names()
                or any(c in library for c in '<>:"/\\|?*') or library in ('.', '..')):
            raise ValueError(f"'{library}' is a built-in library; patterns can't be saved there.")
        return self.user_libraries_root() / library

    def create_library(self, name: str) -> tuple:
        """Create an empty user-side library folder. Returns (ok, message)."""
        name = ''.join(c for c in (name or '') if c not in '<>:"/\\|?*').strip().strip('.')
        if not name:
            return False, "Please enter a valid library name."
        if name == 'user' or name in self._NON_LIBRARY_DIRS:
            return False, f"'{name}' is a reserved name."
        try:
            lib_dir = self.library_dir(name)
        except ValueError as e:
            return False, str(e)
        if lib_dir.exists():
            return False, f"Library '{name}' already exists."
        try:
            lib_dir.mkdir(parents=True)
        except Exception as e:
            return False, f"Failed to create library: {e}"
        return True, name

    def _rescue_stray_user_patterns(self):
        """Copy user patterns that v1.17-and-earlier wrote into the install folder
        (installer stash, or the live bundle) into the per-user tree. See
        dollar_detective.pattern_rescue."""
        from dollar_detective import pattern_rescue as pr
        root = self.user_libraries_root()
        if root == self.patterns_dir:
            return
        history = pr.load_shipped_history(self.patterns_dir)
        kw = dict(bundle_patterns_dir=self.patterns_dir, user_root=root,
                  user_flat_dir=self.user_patterns_dir, history=history)
        reports = []
        try:
            # 1) The installer's stash of the previous install's bundle.
            stash = Path(sys.executable).resolve().parent / "pattern_rescue"
            if stash.is_dir():
                stash_reports = [pr.rescue_from(d, **kw)
                                 for d in sorted(stash.iterdir()) if d.is_dir()]
                reports += stash_reports
                if all(r.ok for r in stash_reports):
                    pr.remove_source(stash)
            # 2) Non-built-in folders still in the live bundle (no installer ran).
            live = pr.rescue_from(self.patterns_dir, whole_libraries_only=True, **kw)
            reports.append(live)
            if live.ok:
                for lib in live.libraries:
                    pr.remove_source(self.patterns_dir / lib)
        except Exception as e:
            print(f"Pattern rescue failed: {e}")
        for r in reports:
            self._rescued_files += r.loose_lua
            for err in r.errors:
                print(f"Pattern rescue: {err}")
            if r:
                print(f"Pattern rescue: restored {len(r.files)} file(s)"
                      + (f" ({', '.join(r.libraries)})" if r.libraries else ""))

    def _restamp_rescued_catalogs(self):
        """A pattern rescued out of 'core' carries a C-### SKU that can collide
        with a real core pattern; give it the next free U-### instead."""
        changed = False
        for path in self._rescued_files:
            info = next((i for i in self.lua_patterns.values()
                         if Path(i.file_path) == Path(path)), None)
            if not info or self._sku_prefix(info.catalog) != "C":
                continue
            try:
                p = Path(path)
                p.write_text(self.restamp_catalog_text(
                    p.read_text(encoding="utf-8"), self.next_catalog_sku("U")),
                    encoding="utf-8")
                changed = True
                self._load_lua_patterns()  # so the next SKU sees this one
            except Exception as e:
                print(f"Pattern rescue: could not renumber {path}: {e}")
        self._rescued_files = []
        if changed:
            self.reload()

    def movable_pattern_libraries(self) -> list:
        """User-side libraries a pattern may be moved between: the flat 'user'
        folder plus imported/created add-on libraries. Never core or any shipped
        library."""
        libs = {"user"}
        root = self.user_libraries_root()
        if root and root.exists():
            for d in root.iterdir():
                if (d.is_dir() and d.name not in self._NON_LIBRARY_DIRS
                        and d.name not in self.shipped_library_names()):
                    libs.add(d.name)
        return sorted(libs)

    def move_pattern(self, name: str, target_library: str) -> tuple:
        """Move a user-created pattern (and a copy of its data file, if any) into
        another user-side library. Refuses to move a built-in/shipped pattern or to
        move into core/a shipped library. Returns (ok, message)."""
        # Only ACTIVE patterns are movable. A shadowed name-collision loser keeps
        # the same internal name, so moving it wouldn't stop the clash -- those are
        # resolved by delete/rename via the collision flag instead.
        info = self.lua_patterns.get(name)
        if info is None:
            return False, f"Pattern '{name}' was not found."

        # Source must be a user-side library (never core or a shipped library).
        if info.library in self.shipped_library_names():
            return False, (f"'{name}' is in the built-in '{info.library}' library "
                           "and can't be moved.")

        # Destination must not be core or a shipped/built-in library.
        if target_library == "core" or target_library in self.shipped_library_names():
            return False, f"Patterns can't be moved into the built-in '{target_library}' library."
        if target_library in self._NON_LIBRARY_DIRS:
            return False, f"'{target_library}' is not a valid library name."

        if target_library == info.library:
            return False, f"'{name}' is already in '{target_library}'."

        target_dir = (self.user_patterns_dir if target_library == "user"
                      else (self.user_libraries_root() or self.patterns_dir) / target_library)
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            return False, f"Could not create the destination library: {e}"

        src = Path(info.file_path)
        dest = target_dir / src.name
        if dest.exists():
            return False, f"A file named {src.name} already exists in '{target_library}'."

        import shutil
        try:
            # Copy the data file first (leave the original in place -- other
            # patterns in the source library may share it), then move the .lua.
            if info.data_file:
                data_src = src.parent / Path(info.data_file).name
                if data_src.exists():
                    data_dest = target_dir / data_src.name
                    if not data_dest.exists():
                        shutil.copy2(str(data_src), str(data_dest))
            shutil.move(str(src), str(dest))
        except Exception as e:
            return False, f"Move failed: {e}"

        # Re-stamp the catalog SKU to the destination library's prefix so the SKU
        # reflects where the pattern now lives (unless it already matches). The
        # moved .lua is at `dest`; the engine hasn't reloaded yet, so the old SKU
        # under the old prefix is still what's "loaded" -- fine for numbering.
        try:
            dest_prefix = self._library_prefix(target_library)
            cur = (getattr(info, "catalog", "") or "").strip()
            if self._sku_prefix(cur) != dest_prefix:
                new_sku = self._next_sku(dest_prefix)
                dest.write_text(
                    self.restamp_catalog_text(dest.read_text(encoding="utf-8"), new_sku),
                    encoding="utf-8")
                # Keep any per-user override in sync so the new SKU is what shows.
                if self.settings and self.settings.get_pattern_catalog(name, ""):
                    self.settings.set_pattern_catalog(name, new_sku)
                    self.settings.save()
        except Exception:
            pass

        self.reload()
        return True, f"Moved '{name}' to '{target_library}'."

    def _load_lua_pattern(self, file_path: Path, library: str = "user"):
        """Load a single Lua pattern from file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                script = f.read()

            # Parse metadata from header comment
            metadata = self._parse_lua_metadata(script)

            # Use Pattern: field from header, or filename as fallback
            name = metadata.get('pattern', file_path.stem.upper())

            # Validate syntax
            valid, error = self.sandbox.validate_syntax(script)
            if not valid:
                print(f"Warning: Syntax error in {file_path}: {error}")
                return

            # Determine enabled state from settings (pattern state overrides library state)
            # Default: enabled unless explicitly disabled in settings
            enabled = True
            if self.settings:
                # Check library enabled state first. The bundled "Essentials"
                # library ships DISABLED by default (it duplicates concepts that
                # also live in core/Nicks/Green Guide, so leaving it on would
                # double-fire) — the user enables it deliberately to try it.
                lib_default = library != "Essentials"
                lib_enabled = self.settings.get_library_enabled(library, default=lib_default)
                # Curated shipped set (Ed review): when a whitelist is present, a
                # pattern outside it defaults off. Library state still gates it, and
                # the user's explicit choice overrides both.
                whitelist = getattr(self, '_shipped_enabled', set())
                if whitelist:
                    ship_default = lib_enabled and (name in whitelist)
                else:
                    ship_default = lib_enabled
                # Check pattern-specific state (overrides library + ship default)
                pattern_enabled = self.settings.get_pattern_enabled(name, default=ship_default)
                enabled = pattern_enabled

            # Create pattern info
            info = LuaPatternInfo(
                name=name,
                description=metadata.get('description', ''),
                tier=int(metadata.get('tier', 10)),
                script=script,
                file_path=file_path,
                library=library,
                enabled=enabled,
                display_name=metadata.get('displayname', ''),
                aka=self._dedup_aka(metadata.get('aka', []), name,
                                    metadata.get('displayname', '')),
                examples=metadata.get('examples', []),
                odds=metadata.get('odds', ''),
                per_96m=parse_per_96m(metadata.get('odds', '')),
                price=metadata.get('price', ''),
                catalog=metadata.get('catalog', ''),
                list_mode=str(metadata.get('listmode', '')).strip().lower(),
                book_ref=metadata.get('bookref', ''),
                flippable=bool(metadata.get('flippable', False)),
                # "Overlay: none/off/false/no" hides the pattern from the serial
                # overlay picker (still matches + shows in results). Default shown.
                show_overlay=str(metadata.get('overlay', '')).strip().lower()
                not in ('none', 'off', 'false', 'no', '0'),
            )

            # Load external data file if specified
            data_file = metadata.get('datafile', '')
            if data_file:
                data, data_by_key = self._load_data_file(data_file, file_path)
                info.data_file = data_file
                info.data = data
                info.data_by_key = data_by_key

            # Name-collision handling: the first-loaded pattern wins. Library scan
            # order loads shipped libraries (core, Nicks, ...) before user-side
            # ones, so a built-in beats a user duplicate. Instead of the old
            # behavior (the later one silently overwrote/hid the earlier), set the
            # loser aside, inactive and flagged, so the UI can surface it and the
            # user can rename/move/delete it.
            existing = self.lua_patterns.get(name)
            if existing is not None:
                info.enabled = False
                info.name_collision = True
                info.collision_with = existing.library
                self.shadowed_patterns.append(info)
                return

            self.lua_patterns[name] = info

        except Exception as e:
            print(f"Warning: Failed to load {file_path}: {e}")

    def get_name_collisions(self) -> list:
        """User-side patterns shadowed by a same-named winning pattern (built-in
        or earlier-loaded). Each is inactive; the UI flags these so the user can
        rename/delete them. Shipped-vs-shipped clashes are omitted (nothing the
        user can act on)."""
        return [info for info in self.shadowed_patterns
                if info.library not in self.SHIPPED_LIBRARIES]

    def _parse_lua_metadata(self, script: str) -> dict:
        """Parse metadata from Lua script header comment."""
        metadata = {}

        # Look for header comment block --[[ ... --]]
        match = re.search(r'--\[\[(.*?)--\]\]', script, re.DOTALL)
        if not match:
            # Try line comments at the start
            lines = script.strip().split('\n')
            for line in lines:
                if not line.strip().startswith('--'):
                    break
                # Parse "-- Key: Value" format
                m = re.match(r'--\s*(\w+):\s*(.+)', line)
                if m:
                    key = m.group(1).lower()
                    value = m.group(2).strip()
                    metadata[key] = self._parse_metadata_value(key, value)
            return metadata

        header = match.group(1)

        # Parse key: value pairs
        for line in header.split('\n'):
            m = re.match(r'\s*(\w+):\s*(.+)', line)
            if m:
                key = m.group(1).lower()
                value = m.group(2).strip()
                metadata[key] = self._parse_metadata_value(key, value)

        return metadata

    def _parse_metadata_value(self, key: str, value: str) -> Any:
        """Parse a metadata value based on its key."""
        if key == 'tier':
            try:
                return int(value)
            except ValueError:
                return 10
        elif key == 'examples':
            # Parse JSON-like list ["a", "b"]
            try:
                import json
                return json.loads(value)
            except:
                return [value]
        elif key == 'aka':
            # Comma-separated aliases (hand-typed), e.g. "AKA: 3OAK, Three of a Kind".
            return [a.strip() for a in value.split(',') if a.strip()]
        elif key in ('enabled', 'flippable'):
            return value.lower() in ('true', 'yes', '1')
        elif key == 'datafile':
            # Keep as string path
            return value
        else:
            return value

    def _load_data_file(self, data_file: str, lua_file_path: Path) -> tuple:
        """
        Load external data file for a pattern.

        Path resolution:
        1. If starts with 'data/': look in patterns/data/
        2. Otherwise: resolve relative to the .lua file's directory

        Args:
            data_file: Relative path to data file from pattern header
            lua_file_path: Path to the Lua pattern file

        Returns:
            (data, data_by_key) tuple, or (None, None) on error
        """
        # Resolve path
        if data_file.startswith('data/'):
            file_path = self.patterns_dir / data_file
        else:
            file_path = lua_file_path.parent / data_file

        # Containment: a DataFile must live beside its pattern or in the shared
        # patterns/data folder. Without this, a shared pattern could name an
        # absolute or ../ path and read any .csv/.json on the machine into its
        # match message.
        try:
            resolved = file_path.resolve()
            allowed = (lua_file_path.parent.resolve(),
                       (self.patterns_dir / 'data').resolve())
            if not any(resolved.is_relative_to(root) for root in allowed):
                print(f"Warning: Data file outside the pattern folder, ignored: {data_file}")
                return None, None
        except (OSError, ValueError):
            return None, None

        if not file_path.exists():
            print(f"Warning: Data file not found: {file_path}")
            return None, None

        try:
            suffix = file_path.suffix.lower()
            if suffix == '.csv':
                return self._load_csv(file_path)
            elif suffix == '.json':
                return self._load_json(file_path)
            else:
                print(f"Warning: Unsupported data file format: {suffix}")
                return None, None
        except Exception as e:
            print(f"Warning: Failed to load {file_path}: {e}")
            return None, None

    def _load_csv(self, file_path: Path) -> tuple:
        """
        Load CSV file as list of dicts with key lookup.

        Returns:
            (rows, data_by_key) where:
            - rows: list of dicts with column names as keys
            - data_by_key: dict keyed by first column value
        """
        import csv
        with open(file_path, 'r', newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames
            rows = list(reader)

        # Build key lookup from first column
        data_by_key = {}
        if rows and fieldnames:
            first_col = fieldnames[0]
            for row in rows:
                key = row.get(first_col, '')
                if key:
                    data_by_key[key] = row

        return rows, data_by_key

    def _load_json(self, file_path: Path) -> tuple:
        """
        Load JSON file.

        Returns:
            (data, None) - JSON data can be any structure, no automatic key lookup
        """
        import json
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data, None

    def reload(self):
        """Reload all Lua patterns."""
        self._load_lua_patterns()
        self.reload_price_overrides()

    def classify(self, serial: str, metadata: dict = None) -> List[PatternMatchV3]:
        """
        Classify a serial number against all patterns.

        Args:
            serial: Serial number to classify
            metadata: Optional metadata dict for pattern matching

        Returns:
            List of PatternMatchV3 sorted by tier, then rarity (per 96M,
            rarest first), then name.
        """
        matches = []

        # Get digits for validation
        digits = ''.join(c for c in serial if c.isdigit())
        if len(digits) != 8:
            return []

        # Run Lua patterns
        base_ctx = create_context(serial, metadata)
        for name, info in self.lua_patterns.items():
            if not info.enabled:
                continue

            try:
                # Create context with pattern's data injected
                ctx = base_ctx.copy()
                if info.data is not None:
                    ctx['data'] = info.data
                if info.data_by_key is not None:
                    ctx['data_by_key'] = info.data_by_key

                result = self.sandbox.execute(info.script, ctx)
                if not result.success:
                    self._report_pattern_error(name, result.error)
                if result.success and result.matched:
                    matches.append(PatternMatchV3(
                        name=name,
                        description=info.description,
                        tier=self._effective_tier(name, info.tier),
                        highlights=result.highlights,
                        connectors=result.connectors,
                        group_boxes=result.group_boxes,
                        message=result.message,
                        source="lua",
                        per_96m=info.per_96m,
                    ))
            except Exception as e:
                # Log but don't fail on individual pattern errors
                pass

        # Sort by tier, then by rarity (fewer per 96M = rarer, listed first),
        # then by name. Patterns with no computed odds sort last within their
        # tier (None -> +inf) so a known-rare pattern never loses its spot to
        # one whose odds simply haven't been computed yet.
        matches.sort(key=lambda m: (
            m.tier,
            m.per_96m if m.per_96m is not None else float('inf'),
            m.name,
        ))
        return matches

    def _report_pattern_error(self, name: str, error: str) -> None:
        """Log a pattern's run error once per (pattern, error) per engine, so a
        broken or misfed pattern is visible in the debug log without flooding it
        (it would otherwise repeat for every bill)."""
        seen = self.__dict__.setdefault('_reported_errors', set())
        key = (name, (error or '')[:200])
        if key in seen:
            return
        seen.add(key)
        try:
            from dollar_detective.debug_logger import dlog
        except Exception:       # e.g. the web app, which vendors only the engine
            print(f"[pattern error] {name}: {error}")
            return
        dlog("pattern.error", pattern=name, error=(error or '')[:500])

    def classify_simple(self, serial: str, metadata: dict = None) -> List[str]:
        """Return just pattern names."""
        return [m.name for m in self.classify(serial, metadata)]

    def classify_reference(self, serial: str, allowed, metadata: dict = None) -> List[str]:
        """Classify against a specific set of pattern names (a reference/'originals'
        selection), ignoring the current enabled state. Temporarily enables only
        the names in `allowed`, then restores. No settings are written."""
        allowed = set(allowed)
        snapshot = {name: p.enabled for name, p in self.lua_patterns.items()}
        try:
            for name, p in self.lua_patterns.items():
                p.enabled = name in allowed
            return self.classify_simple(serial, metadata)
        finally:
            for name, p in self.lua_patterns.items():
                p.enabled = snapshot.get(name, p.enabled)

    def classify_full(self, serial: str, metadata: dict = None) -> List[str]:
        """Classify against the ENTIRE installed library, ignoring the current
        enabled/disabled selection. Temporarily enables every pattern in memory
        (no settings are written) and restores the prior state afterward. Used by
        the Core-vs-Full coverage check to see what a lean set would miss."""
        snapshot = {name: p.enabled for name, p in self.lua_patterns.items()}
        try:
            for p in self.lua_patterns.values():
                p.enabled = True
            return self.classify_simple(serial, metadata)
        finally:
            for name, p in self.lua_patterns.items():
                p.enabled = snapshot.get(name, p.enabled)

    def get_digit_highlights(self, serial: str, pattern_names: List[str]) -> dict:
        """
        Get combined highlight and connector data for specified patterns.

        Args:
            serial: Serial number
            pattern_names: List of pattern names to get highlights for

        Returns:
            Dict with 'highlights', 'connectors', and 'group_boxes' lists
        """
        digits = ''.join(c for c in serial if c.isdigit())
        if len(digits) != 8:
            return {'highlights': [], 'connectors': [], 'group_boxes': []}

        # Initialize per-position highlights
        all_highlights = []
        for i, d in enumerate(digits):
            all_highlights.append({
                'position': i,
                'digit': d,
                'highlights': []
            })

        all_connectors = []
        all_group_boxes = []

        for pattern_name in pattern_names:
            # Check if it's a Lua pattern
            if pattern_name in self.lua_patterns:
                info = self.lua_patterns[pattern_name]
                # Draw the overlay for any explicitly-requested pattern
                # regardless of its enabled state: callers pass a specific
                # pattern the bill already matched (the selected overlay) or one
                # being previewed, and want its highlights even if the set it
                # belongs to is currently disabled — e.g. after an A/B library
                # toggle, a bill's stored classification can reference a
                # now-disabled pattern. result.matched is the real gate.
                ctx = create_context(serial)
                # Inject pattern's data if available
                if info.data is not None:
                    ctx['data'] = info.data
                if info.data_by_key is not None:
                    ctx['data_by_key'] = info.data_by_key
                result = self.sandbox.execute(info.script, ctx)
                if result.success and result.matched:
                    # Merge Lua highlights
                    self._merge_lua_highlights(all_highlights, result.highlights, pattern_name)
                    # Add connectors
                    for conn in result.connectors:
                        conn['pattern'] = pattern_name
                        all_connectors.append(conn)
                    # Add group boxes
                    for gb in result.group_boxes:
                        gb['pattern'] = pattern_name
                        all_group_boxes.append(gb)

        return {'highlights': all_highlights, 'connectors': all_connectors, 'group_boxes': all_group_boxes}

    def _merge_lua_highlights(self, all_highlights: list, lua_highlights: list, pattern_name: str):
        """Merge Lua script highlights into the per-position format."""
        for h in lua_highlights:
            positions = h.get('positions', [])
            color = h.get('color', 'gray')
            label = h.get('label', '')
            # 'box' (default), 'x' (X only, no box), or 'boxed_x' (box + X). Used to
            # mark an EXCLUDED/leftover digit with an X instead of a box, which
            # can't be mistaken for a match the way a muted box can.
            style = h.get('style', '')

            for pos in positions:
                if 0 <= pos < 8:
                    all_highlights[pos]['highlights'].append({
                        'pattern': pattern_name,
                        'color': color,
                        'style': style,
                        'reason': label or f'{pattern_name} match'
                    })

    def execute_pattern(self, pattern_name: str, serial: str, metadata: dict = None) -> LuaExecutionResult:
        """
        Execute a specific pattern and get detailed result.

        Args:
            pattern_name: Name of the pattern to execute
            serial: Serial number to test
            metadata: Optional metadata

        Returns:
            LuaExecutionResult with full details
        """
        if pattern_name in self.lua_patterns:
            info = self.lua_patterns[pattern_name]
            ctx = create_context(serial, metadata)
            # Inject pattern's data if available
            if info.data is not None:
                ctx['data'] = info.data
            if info.data_by_key is not None:
                ctx['data_by_key'] = info.data_by_key
            return self.sandbox.execute(info.script, ctx)
        else:
            # Pattern not found
            return LuaExecutionResult(
                success=False,
                matched=False,
                message=f"Pattern '{pattern_name}' not found"
            )

    def test_script(self, script: str, serial: str, metadata: dict = None, debug: bool = False) -> LuaExecutionResult:
        """
        Test a pattern script without saving it.

        Args:
            script: Lua script code
            serial: Serial number to test
            metadata: Optional metadata
            debug: If True, enable log() function to collect debug messages

        Returns:
            LuaExecutionResult with execution details and debug_log
        """
        ctx = create_context(serial, metadata)
        return self.sandbox.execute(script, ctx, debug=debug)

    def validate_script(self, script: str) -> tuple:
        """
        Validate Lua script syntax.

        Returns:
            (is_valid, error_message)
        """
        return self.sandbox.validate_syntax(script)

    def save_user_pattern(self, name: str, script: str, description: str = "",
                          tier: int = 5, examples: list = None,
                          library: str = "user", display_name: str = "",
                          aka: list = None, catalog: str = "") -> bool:
        """
        Save a user pattern to a library directory.

        Args:
            name: Pattern name (will be converted to filename)
            script: Lua script code
            description: Pattern description
            tier: Pattern tier (1-10)
            examples: Example serial numbers
            library: Library directory name (default: "user")
            display_name: User-friendly name for GUI display
            aka: Search aliases (written as "AKA: a, b, c")

        Returns:
            True if saved successfully
        """
        # Determine the target directory based on library (always the writable
        # per-user tree; never a built-in library in the install folder).
        try:
            target_dir = self.library_dir(library)
        except ValueError as e:
            print(f"Error saving pattern: {e}")
            return False

        # Ensure directory exists
        target_dir.mkdir(parents=True, exist_ok=True)

        # Create filename from pattern name
        filename = name.lower().replace(' ', '_') + '.lua'
        file_path = target_dir / filename

        # Catalog SKU: preserve an already-assigned one (SKUs are stable, so an
        # edit must not renumber), else assign the next free SKU under this
        # library's prefix (flat 'user' -> U, each named library its own letter).
        # Core patterns are numbered C-### out-of-band.
        import re as _re
        # A caller-supplied catalog wins (lets an edit renumber the pattern); else
        # preserve an already-assigned SKU (stable id, an edit must not renumber),
        # else assign the next free one under this library's prefix.
        catalog = (catalog or "").strip()
        if not catalog and file_path.exists():
            try:
                m = _re.search(r'^\s*Catalog:\s*(.+)$',
                               file_path.read_text(encoding='utf-8'), _re.MULTILINE)
                if m:
                    catalog = m.group(1).strip()
            except Exception:
                catalog = ""
        if not catalog:
            try:
                catalog = self.next_catalog_sku(self._library_prefix(library))
            except Exception:
                catalog = ""

        # Build header
        header_lines = [
            '--[[',
            f'Pattern: {name}',
        ]
        if display_name:
            header_lines.append(f'DisplayName: {display_name}')
        if catalog:
            header_lines.append(f'Catalog: {catalog}')
        header_lines.extend([
            f'Description: {description}',
            f'Tier: {tier}',
        ])
        if aka:
            header_lines.append('AKA: ' + ', '.join(str(a).strip() for a in aka if str(a).strip()))
        if examples:
            import json
            header_lines.append(f'Examples: {json.dumps(examples)}')
        header_lines.append('--]]')
        header = '\n'.join(header_lines)

        # Strip any existing header block(s) from the script to avoid duplicates
        import re
        # Remove all --[[ ... --]] blocks at the start of the script
        cleaned_script = script.strip()
        while cleaned_script.startswith('--[['):
            # Find the closing --]]
            end_pos = cleaned_script.find('--]]')
            if end_pos != -1:
                cleaned_script = cleaned_script[end_pos + 4:].strip()
            else:
                break  # Malformed header, stop trying

        # Combine header and cleaned script
        full_script = f"{header}\n\n{cleaned_script}"

        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(full_script)

            # Reload to pick up the new pattern
            self._load_lua_pattern(file_path, library=library)
            return True

        except Exception as e:
            print(f"Error saving pattern: {e}")
            return False

    @staticmethod
    def normalize_serial_list(numbers, pad: bool = True) -> Tuple[List[str], int, int]:
        """Normalize a user-supplied list of numbers for a list pattern.

        Accepts either a list of strings or one blob (any mix of commas, spaces
        and newlines). Each token is reduced to its digits; tokens with no digits
        are ignored and tokens longer than 8 digits are skipped as invalid
        (nothing longer than 8 digits can be a serial or appear inside one).
        Duplicates are removed, original order preserved.

        pad=True  (whole-serial / exact lists): 1-8 digit tokens are left-padded
                  to 8 (serials are printed zero-padded), e.g. 902100 -> 00902100.
        pad=False (contains lists, e.g. years):  tokens are kept as typed, so a
                  4-digit year stays "1974" and matches anywhere in the serial.

        Returns (values, duplicates_removed, skipped_too_long).
        """
        if isinstance(numbers, str):
            tokens = re.split(r"[\s,;]+", numbers.strip())
        else:
            tokens = []
            for item in numbers:
                tokens.extend(re.split(r"[\s,;]+", str(item).strip()))

        values: List[str] = []
        seen = set()
        duplicates = 0
        skipped = 0
        for tok in tokens:
            digits = re.sub(r"\D", "", tok)
            if not digits:
                continue
            if len(digits) > 8:
                skipped += 1
                continue
            s = digits.zfill(8) if pad else digits
            if s in seen:
                duplicates += 1
                continue
            seen.add(s)
            values.append(s)
        return values, duplicates, skipped

    # Serial layout for a calendar date -> 8 digits. Keys match the date family's
    # DisplayName styles (M/D/Y = US MMDDYYYY, D/M/Y = EU DDMMYYYY, Y/M/D = YYYYMMDD).
    DATE_FORMATS = ("MDY", "DMY", "YMD")

    @staticmethod
    def dates_to_serials(text, formats, input_order: str = "MDY") -> Tuple[List[str], int, int]:
        """Turn a list of typed calendar dates into 8-digit serial strings.

        text: one date per line (separators /-. or spaces), e.g. "11/22/1975".
        input_order: how to read the TYPED dates ("MDY"/"DMY"/"YMD").
        formats: which serial layouts to emit per date (subset of DATE_FORMATS).

        Each valid date is rendered in every requested layout; invalid/malformed
        dates are skipped. Years must be 1-9999 (4-digit in the serial). Leap-day
        and per-month day limits are enforced via datetime. Dedupes, order kept.

        Returns (serials, valid_dates, skipped).
        """
        import datetime
        want = [f for f in (formats or ()) if f in PatternEngineV3.DATE_FORMATS]
        if not want:
            want = ["MDY"]
        serials: List[str] = []
        seen = set()
        valid = 0
        skipped = 0
        for line in re.split(r"[\n;]+", text or ""):
            line = line.strip()
            if not line:
                continue
            parts = [p for p in re.split(r"\D+", line) if p]
            if len(parts) != 3:
                skipped += 1
                continue
            try:
                a, b, c = int(parts[0]), int(parts[1]), int(parts[2])
            except ValueError:
                skipped += 1
                continue
            if input_order == "DMY":
                d, m, y = a, b, c
            elif input_order == "YMD":
                y, m, d = a, b, c
            else:  # MDY
                m, d, y = a, b, c
            if not (1 <= y <= 9999):
                skipped += 1
                continue
            try:
                datetime.date(y, m, d)  # validates month/day incl. leap years
            except ValueError:
                skipped += 1
                continue
            valid += 1
            for fmt in want:
                if fmt == "DMY":
                    s = f"{d:02d}{m:02d}{y:04d}"
                elif fmt == "YMD":
                    s = f"{y:04d}{m:02d}{d:02d}"
                else:
                    s = f"{m:02d}{d:02d}{y:04d}"
                if len(s) == 8 and s not in seen:
                    seen.add(s)
                    serials.append(s)
        return serials, valid, skipped

    def save_list_pattern(self, name: str, numbers, *, mode: str = "exact",
                          display_name: str = "", description: str = "",
                          tier: int = 5, price: str = "",
                          library: str = "user", aka: list = None) -> dict:
        """Create a list pattern from a raw list of numbers, with no hand-written
        Lua. Two match modes:

          mode="exact"    — the WHOLE 8-digit serial must be on the list
                            (e.g. Vampire / Exemplifier serials). Odds are
                            computed exactly from the in-range list size.
          mode="contains" — the serial CONTAINS any number from the list anywhere
                            (e.g. a list of years 1974, 2002, …). Odds are left
                            blank (not cheaply computable for substring matches).

        Writes a sibling CSV (one value per row) as the pattern's DataFile and a
        small lookup Lua.

        Returns a summary dict:
          {ok, error, mode, count, duplicates, skipped, odds, catalog, examples, library}
        """
        import json as _json

        mode = "contains" if mode == "contains" else "exact"
        values, duplicates, skipped = self.normalize_serial_list(
            numbers, pad=(mode == "exact"))
        result = {"ok": False, "error": "", "mode": mode, "count": len(values),
                  "duplicates": duplicates, "skipped": skipped, "odds": "",
                  "catalog": "", "examples": [], "library": library}
        if not values:
            result["error"] = "No valid numbers (1-8 digits) found in the list."
            return result

        # Target directory (mirror save_user_pattern).
        try:
            target_dir = self.library_dir(library)
        except ValueError as e:
            result["error"] = str(e)
            return result
        target_dir.mkdir(parents=True, exist_ok=True)

        base = name.lower().replace(' ', '_')
        lua_path = target_dir / f"{base}.lua"
        csv_path = target_dir / f"{base}.csv"

        # Preserve an existing SKU (stable), else assign the next free one.
        catalog = ""
        if lua_path.exists():
            try:
                m = re.search(r'^\s*Catalog:\s*(.+)$',
                              lua_path.read_text(encoding='utf-8'), re.MULTILINE)
                if m:
                    catalog = m.group(1).strip()
            except Exception:
                catalog = ""
        if not catalog:
            try:
                catalog = self.next_catalog_sku(self._library_prefix(library))
            except Exception:
                catalog = ""

        # Odds + examples depend on the mode.
        odds = ""
        if mode == "exact":
            # Each listed serial in [1, 96M] shows up once per 96M block, so
            # per_96m = count of in-range entries -> exact, instant odds.
            per_96m = sum(1 for s in values if 1 <= int(s) <= 96_000_000)
            if per_96m > 0:
                one_in_x = round(96_000_000 / per_96m)
                odds = f"1 in {one_in_x:,} ({per_96m:,} per 96M)"
            examples = values[:4]
        else:
            # "contains": odds aren't cheaply computable (overlapping positions),
            # so leave the header blank. Build 8-digit example serials that embed
            # the first few list values so the preview generator has something.
            examples = [(v + "0" * (8 - len(v)))[:8] for v in values[:4]]

        header_lines = ['--[[', f'Pattern: {name}']
        if display_name:
            header_lines.append(f'DisplayName: {display_name}')
        if catalog:
            header_lines.append(f'Catalog: {catalog}')
        header_lines.append(f'Description: {description}')
        header_lines.append(f'Tier: {tier}')
        header_lines.append(f'Examples: {_json.dumps(examples)}')
        if aka:
            header_lines.append('AKA: ' + ', '.join(str(a).strip() for a in aka if str(a).strip()))
        if odds:
            header_lines.append(f'Odds: {odds}')
        if price:
            header_lines.append(f'Price: {price}')
        header_lines.append(f'DataFile: {base}.csv')
        # Marker so the editor can route Edit back to the list editor and reload
        # the numbers from the CSV (rather than dropping into raw Lua).
        header_lines.append(f'ListMode: {mode}')
        header_lines.append('--]]')
        header = '\n'.join(header_lines)

        if mode == "exact":
            body = (
                "\n"
                "-- List pattern (exact): matches when the full 8-digit serial is on\n"
                "-- the imported list. The list lives in the sibling CSV (DataFile\n"
                "-- above), loaded as ctx.data_by_key keyed by the serial string.\n"
                "function match(ctx)\n"
                "    if not ctx.data_by_key then\n"
                "        return {matched = false}\n"
                "    end\n"
                "    if ctx.data_by_key[ctx.digits] then\n"
                "        return {\n"
                "            matched = true,\n"
                "            group_boxes = {{from = 0, to = 7, color = \"gold\", thickness = 3}},\n"
                "            message = \"On list\"\n"
                "        }\n"
                "    end\n"
                "    return {matched = false}\n"
                "end\n"
            )
        else:
            body = (
                "\n"
                "-- List pattern (contains): matches when the serial contains any\n"
                "-- number from the imported list anywhere in it (e.g. a year). The\n"
                "-- list lives in the sibling CSV (DataFile above). We scan every\n"
                "-- substring, longest first, so the biggest matching run is boxed.\n"
                "function match(ctx)\n"
                "    if not ctx.data_by_key then\n"
                "        return {matched = false}\n"
                "    end\n"
                "    local d = ctx.digits\n"
                "    for len = #d, 1, -1 do\n"
                "        for start = 1, #d - len + 1 do\n"
                "            local sub = d:sub(start, start + len - 1)\n"
                "            if ctx.data_by_key[sub] then\n"
                "                return {\n"
                "                    matched = true,\n"
                "                    group_boxes = {{from = start - 1, to = start + len - 2, color = \"gold\", thickness = 3}},\n"
                "                    message = \"Contains \" .. sub\n"
                "                }\n"
                "            end\n"
                "        end\n"
                "    end\n"
                "    return {matched = false}\n"
                "end\n"
            )

        try:
            import csv as _csv
            with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = _csv.writer(f)
                writer.writerow(["serial"])
                for s in values:
                    writer.writerow([s])
            with open(lua_path, 'w', encoding='utf-8') as f:
                f.write(header + "\n" + body)
            self._load_lua_pattern(lua_path, library=library)
        except Exception as e:
            result["error"] = str(e)
            return result

        result.update(ok=True, odds=odds, catalog=catalog, examples=examples)
        return result

    def delete_user_pattern(self, name: str) -> bool:
        """
        Delete a user pattern.

        Args:
            name: Pattern name

        Returns:
            True if deleted successfully
        """
        if name not in self.lua_patterns:
            return False

        info = self.lua_patterns[name]

        # Only patterns in a user-side library (the flat 'user' folder or a
        # created/imported library) -- never a built-in one.
        if not self.is_pattern_editable(name):
            return False
        try:
            Path(info.file_path).resolve().relative_to(self.user_libraries_root().resolve())
        except ValueError:
            return False

        try:
            fp = Path(info.file_path)
            fp.unlink()
            del self.lua_patterns[name]
            # Its sibling data file (a list pattern's CSV), unless another
            # pattern still uses it.
            if info.data_file and not info.data_file.replace('\\', '/').startswith('data/'):
                data = fp.parent / Path(info.data_file).name
                if data.exists() and not any(
                        Path(o.file_path).parent == fp.parent and o.data_file
                        and Path(o.data_file).name == data.name
                        for o in self.lua_patterns.values()):
                    try:
                        data.unlink()
                    except Exception:
                        pass
            return True
        except Exception as e:
            print(f"Error deleting pattern: {e}")
            return False

    def delete_collision(self, file_path) -> bool:
        """Delete a shadowed (name-collision) user-side pattern file, then reload.
        For safety only a file currently in the user-side collision list can be
        removed this way (used to resolve a duplicate that hides a built-in)."""
        fp = Path(file_path)
        if str(fp) not in {str(c.file_path) for c in self.get_name_collisions()}:
            return False
        try:
            fp.unlink()
        except Exception as e:
            print(f"Error deleting duplicate pattern: {e}")
            return False
        self.reload()
        return True

    # Short words that read better lowercased mid-name (else the "short uppercase
    # acronym" rule below keeps them uppercase, giving "Sum 61 OR 11").
    _JOINER_WORDS = {'OF', 'IN', 'OR', 'AND', 'FOR', 'THE', 'A', 'TO', 'ON', 'AT', 'BY'}

    def _dedup_aka(self, aka: list, name: str, display_name: str) -> list:
        """Keep alias entries that add something, dropping any that merely restate
        the pattern's name, DisplayName, or auto-friendly name (case/underscore-
        insensitive). Also de-dupes the list against itself, preserving order."""
        def norm(s: str) -> str:
            return (s or "").strip().lower().replace("_", " ")
        skip = {norm(name), norm(display_name), norm(self._make_friendly_name(name))}
        skip.discard("")
        out, seen = [], set()
        for a in (aka or []):
            n = norm(a)
            if not n or n in skip or n in seen:
                continue
            seen.add(n)
            out.append(a.strip())
        return out

    def _effective_aka(self, name: str, info) -> list:
        """Effective aliases = the pattern's shipped AKA header plus any the user
        added (settings layer), merged and de-duped. The user layer is what lets a
        read-only core pattern gain aliases without editing its .lua."""
        # getattr guard: a vendored/downstream engine (dd-web) may carry an older
        # settings object without get_pattern_aka -- fall back to no user aliases
        # rather than crash.
        user = []
        display = ""
        if self.settings:
            user = getattr(self.settings, 'get_pattern_aka', lambda _n: [])(name) or []
            display = self.settings.get_pattern_label(name) or ""
        display = display or getattr(info, 'display_name', '') or ""
        return self._dedup_aka(list(info.aka) + list(user), name, display)

    def _make_friendly_name(self, name: str) -> str:
        """Convert PATTERN_NAME to 'Pattern Name' for display."""
        # Split on underscores and capitalize each word
        words = name.split('_')
        # Keep numbers/acronyms as-is, title-case others
        result = []
        for i, word in enumerate(words):
            if i > 0 and word.upper() in self._JOINER_WORDS:
                # Lowercase joiner words mid-name (of/in/or/and), not the first word
                result.append(word.lower())
            elif word.isdigit() or (len(word) <= 2 and word.isupper()):
                # Keep short acronyms and numbers as-is (e.g., "6M", "12M")
                result.append(word)
            else:
                result.append(word.capitalize())
        return ' '.join(result)

    def _effective_tier(self, name: str, base_tier: int) -> int:
        """The pattern's tier with the user's settings-layer override applied.

        Mirrors the label override: a user can reorder a pattern (e.g. its
        placement in the overlay cycle, which sorts lowest tier first) by its
        perceived value without editing the .lua. Falls back to the .lua tier."""
        if self.settings:
            override = self.settings.get_pattern_tier(name)
            if override:
                return int(override)
        return base_tier

    def _effective_flippable(self, name: str, base: bool) -> bool:
        """The pattern's Flippable flag with the user's settings override applied
        (None override = use the .lua Flippable header)."""
        if self.settings:
            override = self.settings.get_pattern_flippable(name)
            if override is not None:
                return bool(override)
        return bool(base)

    def get_pattern_info(self, name: str) -> Optional[dict]:
        """Get info about a pattern."""
        if name in self.lua_patterns:
            info = self.lua_patterns[name]
            # User label override (settings layer) wins over the .lua DisplayName,
            # so a read-only core pattern can be relabeled without editing it.
            label_override = self.settings.get_pattern_label(name) if self.settings else ""
            result = {
                'name': info.name,
                'display_name': label_override or info.display_name or self._make_friendly_name(info.name),
                'library': info.library,
                'description': info.description,
                'tier': self._effective_tier(name, info.tier),
                'flippable': self._effective_flippable(name, info.flippable),
                'enabled': info.enabled,
                'source': 'lua',
                'examples': info.examples,
                'aka': self._effective_aka(name, info),
                'odds': info.odds,
                'price': self.resolve_price(name),        # CSV override -> header
                'price_range': self.resolve_price(name),  # alias (back-compat)
                'catalog': info.catalog,    # Shipped catalog SKU (e.g. "C-004")
                'script': info.script
            }
            # Include data file info if present
            if info.data_file:
                result['data_file'] = info.data_file
                result['data_loaded'] = info.data is not None
            return result
        return None

    def reload_price_overrides(self):
        """(Re)load the group-editable price overrides CSV into memory. Guarded:
        a missing file or a missing pattern_prices module (e.g. an older vendored
        copy) just leaves prices at their shipped header values."""
        try:
            from dollar_detective import pattern_prices
            self.price_overrides = pattern_prices.load_overrides()
        except Exception:
            self.price_overrides = {}

    def resolve_price(self, name: str) -> str:
        """Display price string for a pattern: the CSV override's free-text
        `price` for its catalog SKU wins, else the shipped Lua `Price:` header
        value. Empty string if neither."""
        info = self.lua_patterns.get(name)
        if info is None:
            return ""
        # Key the price on the EFFECTIVE SKU (per-user override, else header), so a
        # catalog edit/override lines the pattern up with its prices-CSV row.
        sku = (self.resolve_pattern_catalog(name) or "").strip()
        if sku and sku in self.price_overrides:
            display = (self.price_overrides[sku].get("display") or "").strip()
            if display:
                return display
        return info.price or ""

    def resolve_price_number(self, name: str):
        """Numeric price for a pattern as ``(circ, unc)`` floats (either may be
        None). ``circ`` is the primary/circulated value used for the price column
        and sorting; ``unc`` is the optional uncirculated value. Resolution:
        the CSV override's numeric columns win; a missing ``circ`` is derived from
        the low end of the override's display string, then from the shipped
        header price."""
        info = self.lua_patterns.get(name)
        if info is None:
            return (None, None)
        circ = unc = None
        display = ""
        sku = (self.resolve_pattern_catalog(name) or "").strip()
        rec = self.price_overrides.get(sku) if sku else None
        if rec:
            circ = rec.get("circ")
            unc = rec.get("unc")
            display = rec.get("display") or ""
        if circ is None:
            try:
                from dollar_detective.pattern_prices import parse_price_number
            except Exception:
                parse_price_number = _parse_price_low
            circ = parse_price_number(display)
            if circ is None:
                circ = parse_price_number(info.price or "")
        return (circ, unc)

    def _existing_catalog_skus(self) -> set:
        """Every catalog SKU currently in use: loaded patterns' header SKUs plus
        any per-user overrides."""
        skus = set()
        for info in self.lua_patterns.values():
            s = (getattr(info, "catalog", "") or "").strip()
            if s:
                skus.add(s)
        if self.settings:
            try:
                for v in self.settings.pattern_catalogs.values():
                    v = str(v).strip()
                    if v:
                        skus.add(v)
            except Exception:
                pass
        return skus

    @staticmethod
    def _sku_prefix(sku: str) -> str:
        """The letter part of a '<PREFIX>-NNN' SKU, uppercased ('' if not that form)."""
        m = re.match(r"^([A-Za-z]+)-\d+$", (sku or "").strip())
        return m.group(1).upper() if m else ""

    def _library_prefix(self, library: str) -> str:
        """The catalog SKU prefix letter for a library. 'core' (and shipped
        libraries) -> 'C', the flat 'user' library -> 'U'; every other named
        add-on library gets its own letter, assigned once and persisted -- its
        own initial when free, else the next free A-Z -- so each library's SKUs
        are namespaced and can't collide across libraries."""
        if library == "core" or library in self.SHIPPED_LIBRARIES:
            return "C"
        if not library or library == "user":
            return "U"
        if self.settings:
            existing = self.settings.get_library_prefix(library, "")
            if existing:
                return existing
        reserved = {"C", "U"}
        if self.settings:
            try:
                reserved |= {str(p).upper() for p in self.settings.library_prefixes.values() if p}
            except Exception:
                pass
        reserved |= {p for p in (self._sku_prefix(s) for s in self._existing_catalog_skus()) if p}
        init = next((c for c in library.upper() if c.isalpha()), "")
        candidates = ([init] if init else []) + [chr(c) for c in range(ord("A"), ord("Z") + 1)]
        prefix = next((c for c in candidates if c not in reserved), "")
        if not prefix:  # 26+ libraries already: fall back to a 2-char code.
            base, i = (init or "X"), 1
            while f"{base}{i}" in reserved:
                i += 1
            prefix = f"{base}{i}"
        if self.settings:
            try:
                self.settings.set_library_prefix(library, prefix)
                self.settings.save()
            except Exception:
                pass
        return prefix

    def _next_sku(self, prefix: str, used: set = None) -> str:
        """Next free '<prefix>-NNN' not in `used` nor among loaded/override SKUs."""
        rx = re.compile(rf"^{re.escape(prefix)}-(\d+)$")
        taken = set(used or set()) | self._existing_catalog_skus()
        max_n = 0
        for s in taken:
            m = rx.match(str(s).strip())
            if m:
                max_n = max(max_n, int(m.group(1)))
        return f"{prefix}-{max_n + 1:03d}"

    @staticmethod
    def restamp_catalog_text(script: str, new_sku: str) -> str:
        """Return `script` with its Catalog: header set to new_sku -- replacing an
        existing Catalog line, else inserting one right after the Pattern: line."""
        if re.search(r"(?im)^\s*Catalog:\s*.*$", script):
            return re.sub(r"(?im)^(\s*)Catalog:\s*.*$",
                                  lambda m: f"{m.group(1)}Catalog: {new_sku}",
                                  script, count=1)
        if re.search(r"(?im)^\s*Pattern:\s*.*$", script):
            return re.sub(r"(?im)^(\s*Pattern:\s*.*)$",
                                  lambda m: f"{m.group(1)}\nCatalog: {new_sku}",
                                  script, count=1)
        return script

    def next_catalog_sku(self, prefix: str = "C") -> str:
        """The next free catalog SKU in a prefix series, e.g. "C-161" / "U-003".

        Catalog numbers are STABLE identifiers assigned append-only: a new
        pattern takes max(existing) + 1, never slots into a gap (see the catalog
        scheme). Scans every loaded pattern's header SKU plus any per-user
        override so a number is never reused. Zero-padded to 3 digits."""
        import re as _re
        rx = _re.compile(rf"^{_re.escape(prefix)}-(\d+)$")
        max_n = 0
        for info in self.lua_patterns.values():
            m = rx.match((getattr(info, "catalog", "") or "").strip())
            if m:
                max_n = max(max_n, int(m.group(1)))
        if self.settings:
            try:
                for v in self.settings.pattern_catalogs.values():
                    m = rx.match(str(v).strip())
                    if m:
                        max_n = max(max_n, int(m.group(1)))
            except Exception:
                pass
        return f"{prefix}-{max_n + 1:03d}"

    def resolve_pattern_catalog(self, name: str) -> str:
        """Catalog SKU for a pattern: the per-user override wins, else the
        shipped header 'Catalog:' value (e.g. "C-004"). Empty if neither.

        This is the single resolution point for labels etc. -- the header SKU
        ships with the pattern and travels in bundles / to dd-web, while a user
        can still override one through settings.pattern_catalogs."""
        if self.settings:
            try:
                override = self.settings.get_pattern_catalog(name, "")
            except Exception:
                override = ""
            if override:
                return override
        info = self.lua_patterns.get(name)
        return info.catalog if info else ""

    def is_pattern_editable(self, name: str) -> bool:
        """True if the pattern's .lua file can be edited in place (a user / add-on
        library), False for a read-only shipped/core pattern."""
        info = self.lua_patterns.get(name)
        return bool(info) and info.library not in self.shipped_library_names()

    def set_pattern_catalog_header(self, name: str, new_sku: str):
        """Rewrite an EDITABLE pattern's `Catalog:` header to new_sku (the
        canonical SKU that travels in .ddpat bundles and to dd-web), clearing any
        stale per-user override. Blank new_sku removes the Catalog line. For a
        read-only shipped pattern this refuses -- callers use set_pattern_catalog
        (settings override) there instead. Returns (ok, message)."""
        info = self.lua_patterns.get(name)
        if info is None:
            return False, f"Pattern '{name}' was not found."
        if info.library in self.shipped_library_names():
            return False, (f"'{name}' is a built-in pattern; its catalog number "
                           "can only be set as a per-user override.")
        new_sku = (new_sku or "").strip()
        # Collision guard: don't let two patterns share a SKU.
        if new_sku:
            for other in self.lua_patterns:
                if other != name and (self.resolve_pattern_catalog(other) or "").strip() == new_sku:
                    return False, f"Catalog {new_sku} is already used by '{other}'."
        try:
            p = Path(info.file_path)
            txt = p.read_text(encoding="utf-8")
            if new_sku:
                txt = self.restamp_catalog_text(txt, new_sku)
            else:
                txt = re.sub(r"(?im)^[ \t]*Catalog:[ \t]*.*\r?\n?", "", txt, count=1)
            p.write_text(txt, encoding="utf-8")
        except Exception as e:
            return False, f"Could not update the pattern file: {e}"
        # A header edit is authoritative -- drop any per-user override so the new
        # header value is what resolves everywhere.
        if self.settings and self.settings.get_pattern_catalog(name, ""):
            try:
                self.settings.set_pattern_catalog(name, "")
                self.settings.save()
            except Exception:
                pass
        self.reload()
        return True, (f"Catalog for '{name}' set to {new_sku}." if new_sku
                      else f"Catalog number cleared for '{name}'.")

    def get_all_patterns(self) -> dict:
        """Get all patterns."""
        patterns = {}

        for name, info in self.lua_patterns.items():
            patterns[name] = {
                'name': info.name,
                'description': info.description,
                'tier': self._effective_tier(name, info.tier),
                'enabled': info.enabled,
                'source': 'lua',
                'examples': info.examples,
                'aka': self._effective_aka(name, info),
                'odds': info.odds,
                'price': self.resolve_price(name),
            }

        return patterns

    def get_lua_patterns(self) -> Dict[str, LuaPatternInfo]:
        """Get all Lua patterns."""
        return self.lua_patterns.copy()

    def get_user_patterns(self) -> Dict[str, LuaPatternInfo]:
        """Get user-created Lua patterns only."""
        return {
            name: info for name, info in self.lua_patterns.items()
            if str(info.file_path).startswith(str(self.user_patterns_dir))
        }

    def extract_digits(self, serial: str) -> str:
        """Extract numeric portion of serial."""
        return ''.join(c for c in serial if c.isdigit())

    def set_pattern_enabled(self, name: str, enabled: bool):
        """Enable/disable a pattern."""
        if name in self.lua_patterns:
            self.lua_patterns[name].enabled = enabled
            # Persist to settings
            if self.settings:
                self.settings.set_pattern_enabled(name, enabled)

    def sync_enabled_from_settings(self):
        """Refresh every loaded pattern's `enabled` flag from the (shared) settings,
        WITHOUT re-parsing the Lua. Other engine instances (Pattern Manager, the
        results list, the processor) each hold their own in-memory flags; when one
        changes enable/disable, the others go stale until restart. Call this on an
        engine before it's used (Strap Check, Serial Lookup) so it reflects the
        current settings. Mirrors the enabled logic in _load_patterns."""
        if not self.settings:
            return
        whitelist = getattr(self, '_shipped_enabled', set())
        for name, info in self.lua_patterns.items():
            lib_default = info.library != "Essentials"
            lib_enabled = self.settings.get_library_enabled(info.library, default=lib_default)
            if whitelist:
                ship_default = lib_enabled and (name in whitelist)
            else:
                ship_default = lib_enabled
            info.enabled = self.settings.get_pattern_enabled(name, default=ship_default)

    def clear_pattern_enabled(self, name: str):
        """Clear explicit pattern state, reverting to library default.

        This is used when toggling a library checkbox - we want the library
        state to control patterns rather than individual overrides.
        """
        if name in self.lua_patterns:
            info = self.lua_patterns[name]
            # Clear from settings (removes explicit override)
            if self.settings:
                self.settings.clear_pattern_enabled(name)
                # Recalculate enabled state from library default
                lib_enabled = self.settings.get_library_enabled(info.library, default=True)
                info.enabled = lib_enabled

    def get_gas_pump_threshold(self) -> float:
        """Get the GAS_PUMP baseline_variance_min threshold.

        Checks SettingsManager first, then defaults to 3.5.
        """
        if self.settings:
            return self.settings.get_gas_pump_threshold(default=3.5)
        return 3.5

    def set_gas_pump_threshold(self, threshold: float):
        """Set the GAS_PUMP baseline_variance_min threshold and save.

        Updates the SettingsManager and saves to file.
        """
        if self.settings:
            self.settings.set_gas_pump_threshold(threshold)
            self.settings.save()


# Alias for backward compatibility
PatternEngine = PatternEngineV3


# =============================================================================
# TEST
# =============================================================================

if __name__ == "__main__":
    print("Pattern Engine v3 - Lua-Only Test")
    print("=" * 70)

    engine = PatternEngineV3()

    test_serials = [
        ("A88888888B", "solid/8-of-a-kind"),  # All 8s
        ("A12344321B", "radar/palindrome"),  # Palindrome
        ("A12341234B", "repeater"),  # ABCDABCD
        ("A01234567B", "ladder"),  # Full 8-digit ladder
        ("A76543210B", "ladder"),  # Descending
        ("A00001111B", "binary"),  # Only 0s and 1s
        ("A11223344B", "doubles ladder"),  # Pairs forming ladder
    ]

    print("\nClassification test (patterns must match):")
    for serial, desc in test_serials:
        matches = engine.classify(serial)
        names = [m.name for m in matches]
        status = "✓" if names else "✗"
        print(f"{status} {serial} ({desc}): {', '.join(names[:5])}")

    print(f"\nTotal patterns: {len(engine.get_all_patterns())}")
    print(f"  Lua patterns: {len(engine.lua_patterns)}")

    # Show library breakdown
    libs = {}
    for name, info in engine.lua_patterns.items():
        lib = info.library
        if lib not in libs:
            libs[lib] = {'enabled': 0, 'disabled': 0}
        if info.enabled:
            libs[lib]['enabled'] += 1
        else:
            libs[lib]['disabled'] += 1

    print("\n  By library:")
    for lib, counts in sorted(libs.items()):
        print(f"    {lib}: {counts['enabled']} enabled, {counts['disabled']} disabled")

    # Test pattern info
    print("\n" + "=" * 70)
    print("Pattern info test (RADAR):")
    info = engine.get_pattern_info("RADAR")
    if info:
        print(f"  Description: {info.get('description')}")
        print(f"  Tier: {info.get('tier')}")
        print(f"  Odds: {info.get('odds')}")
        print(f"  Price: {info.get('price')}")
    else:
        print("  Pattern not found!")

    # Test script execution
    print("\n" + "=" * 70)
    print("Script execution test:")

    test_script = """
    function match(ctx)
        if ctx.digits == string.reverse(ctx.digits) then
            return {
                matched = true,
                highlights = {{positions = {0, 7}, color = "orange"}},
                connectors = {{from = 0, to = 7, color = "orange"}},
                message = "Palindrome detected!"
            }
        end
        return {matched = false}
    end
    """

    result = engine.test_script(test_script, "A12344321B")
    print(f"  Matched: {result.matched}")
    print(f"  Message: {result.message}")
    print(f"  Highlights: {result.highlights}")
    print(f"  Execution time: {result.execution_time_ms:.2f}ms")
