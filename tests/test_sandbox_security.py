"""Regression tests for untrusted-input handling (Lua patterns, .ddpat, backups).

Each test reproduces an escape or abuse found in the 2026-12 trust audit and
checks it no longer works. A failure here means a shared pattern or file could
again run code, read files, or write outside its folder on a user's machine.

Run with: python -m pytest tests/test_sandbox_security.py
"""
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

pytest.importorskip("lupa")

from dollar_detective.pattern_sandbox import PatternSandbox  # noqa: E402

HELPERS = ROOT / "patterns" / "lib" / "helpers.lua"


def _lua_path(p: Path) -> str:
    return str(p).replace("\\", "/")


def _escape_payload(marker: Path) -> str:
    """Lua text that, if it ever runs outside the sandbox, creates `marker`.
    The `]=]` closes the long-string the old code pasted scripts into."""
    return (
        "function match(ctx) return {matched=false} end\n"
        f"--]=] ) local f = io.open('{_lua_path(marker)}', 'w') f:write('x') f:close() "
        "local _ = load( [=[\n"
    )


def _sandbox(helpers=True):
    sb = PatternSandbox(instruction_limit=200_000, check_interval=10_000)
    if helpers:
        assert sb.load_helpers(HELPERS.read_text(encoding="utf-8"))
    return sb


def _ctx(digits="12345678"):
    return {"digits": digits, "full_serial": f"A{digits}B",
            "digit_list": [int(c) for c in digits], "metadata": {}}


# --- escapes ---------------------------------------------------------------

def test_validate_syntax_cannot_be_escaped(tmp_path):
    marker = tmp_path / "pwned_validate.txt"
    sb = _sandbox()
    sb.validate_syntax(_escape_payload(marker))
    assert not marker.exists()


def test_load_helpers_cannot_be_escaped(tmp_path):
    marker = tmp_path / "pwned_helpers.txt"
    sb = PatternSandbox()
    sb.load_helpers(_escape_payload(marker))
    assert not marker.exists()


def test_no_python_bridge_in_runtime():
    sb = _sandbox()
    lua = sb._get_lua()
    assert lua.eval("python") is None


@pytest.mark.parametrize("expr", [
    "os.getenv('HOME')", "io.open('x')", "load('return 1')", "require('os')",
    "debug.getinfo(1)", "getmetatable('')", "python.eval('1')", "_G.os",
])
def test_dangerous_globals_unavailable(expr):
    sb = _sandbox()
    r = sb.execute(f"function match(ctx) local v = {expr} return {{matched=true}} end", _ctx())
    assert not r.success


def test_odds_sweep_runs_sandboxed(tmp_path):
    from dollar_detective import rarity_estimate
    marker = tmp_path / "pwned_rarity.txt"
    script = (f"io.open('{_lua_path(marker)}','w'):write('x')\n"
              "function match(ctx) return {matched=false} end")
    assert rarity_estimate.can_estimate(script)[0]  # the text gate lets it through...
    with pytest.raises(Exception):
        rarity_estimate._compile(script, HELPERS)   # ...but the sandbox refuses it
    assert not marker.exists()


def test_odds_compile_matches_normal_execution():
    from dollar_detective import rarity_estimate
    script = (ROOT / "patterns" / "core").glob("*.lua")
    script = next(p for p in sorted(script)
                  if rarity_estimate.can_estimate(p.read_text(encoding="utf-8"))[0])
    text = script.read_text(encoding="utf-8")
    fn, build = rarity_estimate._compile(text, HELPERS)
    sb = _sandbox()
    for n in (1, 12345678, 11111111, 12344321, 88888888, 95000000):
        assert fn(build(n)) == sb.execute(text, _ctx(f"{n:08d}")).matched


# --- one pattern must not affect another -----------------------------------

def test_pattern_cannot_poison_shared_libraries():
    sb = _sandbox()
    poison = ("string.find = function() return 1 end\n"
              "string.sub = function() return '7' end\n"
              "COLORS = nil\n"
              "if FLIP_MAP then FLIP_MAP['1'] = 'X' end\n"
              "function match(ctx) return {matched=true} end")
    assert sb.execute(poison, _ctx()).success
    probe = ("function match(ctx)\n"
             "  local a = string.find(ctx.digits, '9', 1, true)\n"
             "  local b = string.sub(ctx.digits, 1, 1)\n"
             "  local f = FLIP_MAP and FLIP_MAP['1'] or '1'\n"
             "  return {matched = (a == nil and b == '1' and f ~= 'X'), message = tostring(a)..b..f}\n"
             "end")
    r = sb.execute(probe, _ctx("12345678"))
    assert r.success and r.matched, r.message or r.error


# --- runaway patterns ------------------------------------------------------

def test_infinite_loop_is_stopped():
    sb = _sandbox()
    r = sb.execute("function match(ctx) while true do end end", _ctx())
    assert not r.success and "ran too long" in r.error


def test_pcall_cannot_swallow_the_watchdog():
    sb = _sandbox()
    r = sb.execute("function match(ctx)\n"
                   "  while true do pcall(function() while true do end end) end\n"
                   "end", _ctx())
    assert not r.success and "ran too long" in r.error
    r = sb.execute("function match(ctx)\n"
                   "  while true do xpcall(function() while true do end end,\n"
                   "                       function(e) while true do end end) end\n"
                   "end", _ctx())
    assert not r.success and "ran too long" in r.error
    # and the sandbox still works afterwards
    assert sb.execute("function match(ctx) return {matched=true} end", _ctx()).matched


def test_memory_is_capped():
    sb = _sandbox()
    r = sb.execute("function match(ctx)\n"
                   "  local t = {} for i = 1, 8 do t[i] = string.rep('x', 64*1024*1024) end\n"
                   "  return {matched=true}\n"
                   "end", _ctx())
    assert not r.success
    assert sb.execute("function match(ctx) return {matched=true} end", _ctx()).matched


# --- files -----------------------------------------------------------------

def test_datafile_cannot_point_outside_pattern_folder(tmp_path):
    from dollar_detective.pattern_engine_v3 import PatternEngineV3
    secret = tmp_path / "outside" / "secret.csv"
    secret.parent.mkdir()
    secret.write_text("key,value\nk,leaked\n")
    lib = tmp_path / "lib_dir"
    lib.mkdir()
    (lib / "ok.csv").write_text("key,value\nk,fine\n")
    pattern = lib / "p.lua"
    engine = PatternEngineV3.__new__(PatternEngineV3)
    engine.patterns_dir = tmp_path / "patterns"
    assert engine._load_data_file(str(secret), pattern) == (None, None)
    assert engine._load_data_file("../outside/secret.csv", pattern) == (None, None)
    data, _ = engine._load_data_file("ok.csv", pattern)
    assert data is not None


def test_backup_restore_blocks_zip_slip(tmp_path):
    from dollar_detective.backup_manager import MANIFEST_NAME, restore_backup
    pdir = tmp_path / "patterns_user"
    escaped_rel = tmp_path / "escaped_rel.txt"
    escaped_abs = tmp_path / "escaped_abs.txt"
    zp = tmp_path / "evil.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr(MANIFEST_NAME, json.dumps({"categories": {"patterns": 1}}))
        z.writestr("data/patterns/user/good.lua", "-- fine")
        z.writestr("data/patterns/user/../escaped_rel.txt", "x")
        z.writestr("data/patterns/user/" + str(escaped_abs), "x")
    restore_backup(zp, ["patterns"], data_dir=tmp_path / "data", patterns_dir=pdir)
    assert (pdir / "good.lua").exists()
    assert not escaped_rel.exists()
    assert not escaped_abs.exists() or escaped_abs.read_text() != "x"


def test_bundle_cannot_target_reserved_library():
    from dollar_detective.pattern_bundle import _avoid_reserved_library
    engine = SimpleNamespace(_NON_LIBRARY_DIRS=frozenset({"lib", "data"}),
                             shipped_library_names=lambda: {"core"})
    for bad in ("lib", "LIB", "data", "core", "Core"):
        assert _avoid_reserved_library(engine, bad).endswith("(imported)")
    assert _avoid_reserved_library(engine, "Green Guide") == "Green Guide"
