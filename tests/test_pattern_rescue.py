"""User libraries are saved, listed, deleted and rescued in the writable per-user
tree -- never the install folder (R-NM6Z27).

Simulates a frozen Windows-style install in tmp:  <app>/DollarDetective.exe,
<app>/_internal/patterns (the read-only bundle), and the per-user data dir.

    venv/bin/python -m pytest tests/test_pattern_rescue.py -q
"""
import json
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from dollar_detective import pattern_rescue as pr  # noqa: E402
from dollar_detective.pattern_engine_v3 import PatternEngineV3  # noqa: E402

USER_LUA = """--[[
Pattern: {name}
DisplayName: {name}
Description: test
Tier: 5
Examples: ["19590000"]
{extra}--]]
function match(ctx)
    return {{matched = ctx.digits:find("1959") ~= nil}}
end
"""


def _lua(name, extra=""):
    return USER_LUA.format(name=name, extra=extra)


@pytest.fixture
def frozen_install(tmp_path, monkeypatch):
    """A fake frozen install. Returns (app_dir, bundle_patterns, user_patterns_root)."""
    app = tmp_path / "app"
    bundle = app / "_internal" / "patterns"
    bundle.mkdir(parents=True)
    for d in ("core", "lib"):
        shutil.copytree(REPO / "patterns" / d, bundle / d)
    for f in ("shipped_enabled.json", "shipped_history.json"):
        shutil.copy2(REPO / "patterns" / f, bundle / f)
    (app / "DollarDetective.exe").write_text("")

    cfg = tmp_path / "cfg"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg))
    monkeypatch.setenv("APPDATA", str(cfg))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(app / "_internal"), raising=False)
    monkeypatch.setattr(sys, "executable", str(app / "DollarDetective.exe"))
    # Keep the test away from the real user settings.
    monkeypatch.setattr(PatternEngineV3, "settings", property(lambda self: None))
    return app, bundle, cfg / "DollarDetective" / "patterns"


def test_history_covers_current_core():
    """Add a core pattern -> run tools/update_shipped_history.py."""
    hist = set(json.loads((REPO / "patterns" / "shipped_history.json")
                          .read_text(encoding="utf-8"))["lua_files"])
    missing = sorted(p.name for p in (REPO / "patterns" / "core").glob("*.lua")
                     if p.name not in hist)
    assert not missing, f"run tools/update_shipped_history.py; missing {missing}"


def test_save_create_delete_stay_in_user_tree(frozen_install):
    app, bundle, user_root = frozen_install
    eng = PatternEngineV3()
    assert eng.user_libraries_root() == user_root

    ok, msg = eng.create_library("ET")
    assert ok and (user_root / "ET").is_dir()
    assert not (bundle / "ET").exists()
    assert eng.create_library("core")[0] is False

    # Library choices: user first, never core.
    libs = eng.movable_pattern_libraries()
    assert "ET" in libs and "user" in libs and "core" not in libs

    assert eng.save_user_pattern("ET_1959", _lua("ET_1959"), library="ET")
    assert (user_root / "ET" / "et_1959.lua").exists()
    assert eng.save_user_pattern("BAD", _lua("BAD"), library="core") is False
    assert not (bundle / "core" / "bad.lua").exists()

    res = eng.save_list_pattern("ET_LIST", "12345678\n87654321", library="ET")
    assert res["ok"], res
    assert (user_root / "ET" / "et_list.csv").exists()
    assert eng.save_list_pattern("X", "12345678", library="core")["ok"] is False

    eng.reload()
    assert eng.lua_patterns["ET_1959"].library == "ET"
    # The reported bug: deleting from a named library failed.
    assert eng.delete_user_pattern("ET_1959")
    assert not (user_root / "ET" / "et_1959.lua").exists()
    # A list pattern's own CSV goes with it.
    assert eng.delete_user_pattern("ET_LIST")
    assert not (user_root / "ET" / "et_list.csv").exists()
    # Built-ins stay protected.
    core_name = next(n for n, i in eng.lua_patterns.items() if i.library == "core")
    assert eng.delete_user_pattern(core_name) is False
    assert "ET" in eng.removable_libraries() and "core" not in eng.removable_libraries()


def test_rescue_from_installer_stash(frozen_install):
    """v1.17 left ET's library + a pattern saved into core in the install folder;
    the new installer stashed that tree in <app>/pattern_rescue/1."""
    app, bundle, user_root = frozen_install
    old = app / "pattern_rescue" / "1"
    shutil.copytree(bundle, old)
    # A culled-but-once-shipped core pattern must NOT come back.
    (old / "core" / "ESS_1959.lua").write_text(_lua("ESS_1959_OLD"))
    # ET's pattern saved into core (with a C- SKU) and its list CSV.
    (old / "core" / "1959_year_note.lua").write_text(
        _lua("1959_YEAR_NOTE", "Catalog: C-161\nDataFile: 1959_year_note.csv\n"))
    (old / "core" / "1959_year_note.csv").write_text("serial\n19590000\n")
    (old / "ET").mkdir()
    (old / "ET" / "birth_year.lua").write_text(_lua("BIRTH_YEAR", "Catalog: E-001\n"))
    # The user already has a same-named file: it must not be overwritten.
    (user_root / "ET").mkdir(parents=True)
    (user_root / "ET" / "keep.lua").write_text("-- mine")
    (old / "ET" / "keep.lua").write_text("-- stale")

    eng = PatternEngineV3()

    assert (user_root / "ET" / "birth_year.lua").exists()
    assert (user_root / "ET" / "keep.lua").read_text() == "-- mine"
    assert (user_root / "user" / "1959_year_note.lua").exists()
    assert (user_root / "user" / "1959_year_note.csv").exists()
    assert not (user_root / "user" / "ESS_1959.lua").exists()
    assert not any((user_root / "user").glob("year_note*.lua"))  # shipped core untouched
    assert not (app / "pattern_rescue").exists()  # stash cleaned up

    assert eng.lua_patterns["BIRTH_YEAR"].library == "ET"
    info = eng.lua_patterns["1959_YEAR_NOTE"]
    assert info.library == "user"
    assert info.catalog.startswith("U-")  # C-161 would clash with real core SKUs
    assert eng.delete_user_pattern("BIRTH_YEAR")


def test_rescue_from_live_bundle(frozen_install):
    """No installer ran (portable copy): a library folder inside the bundle is
    moved out; built-in folders are left alone."""
    app, bundle, user_root = frozen_install
    (bundle / "ET").mkdir()
    (bundle / "ET" / "birth_year.lua").write_text(_lua("BIRTH_YEAR"))
    n_core = len(list((bundle / "core").glob("*.lua")))

    eng = PatternEngineV3()

    assert not (bundle / "ET").exists()
    assert (user_root / "ET" / "birth_year.lua").exists()
    assert len(list((bundle / "core").glob("*.lua"))) == n_core
    assert eng.lua_patterns["BIRTH_YEAR"].library == "ET"
    assert not eng.get_name_collisions()


def test_rescue_from_skips_history_and_current(tmp_path):
    bundle = tmp_path / "bundle"
    (bundle / "core").mkdir(parents=True)
    (bundle / "core" / "a.lua").write_text("x")
    src = tmp_path / "src"
    (src / "core").mkdir(parents=True)
    for n in ("a.lua", "old.lua", "mine.lua"):
        (src / "core" / n).write_text(_lua(n))
    rep = pr.rescue_from(src, bundle_patterns_dir=bundle, user_root=tmp_path / "u",
                         user_flat_dir=tmp_path / "u" / "user", history={"old.lua"})
    assert rep.ok
    assert [p.name for p in rep.loose_lua] == ["mine.lua"]
