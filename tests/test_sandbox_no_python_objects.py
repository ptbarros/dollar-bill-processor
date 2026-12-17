"""No live Python object may ever reach pattern code.

lupa 2.6's attribute_filter can be bypassed (PYSEC-2026-2613, no fixed release),
so the sandbox must not rely on it: everything a pattern can see has to be plain
Lua (strings, numbers, booleans, tables). These tests walk every loaded
pattern's real context and fail on any userdata/function/thread, and check
that numpy scalars -- which the image analysis really produces -- arrive as
ordinary numbers rather than Python objects.
"""
import io
import contextlib
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

np = pytest.importorskip("numpy")
pytest.importorskip("lupa")

from dollar_detective.pattern_sandbox import PatternSandbox, create_context  # noqa: E402

# A pattern that walks everything it can reach in ctx and reports any non-Lua value.
WALKER = r'''
function match(ctx)
  local bad, seen = {}, {}
  local function walk(v, path, depth)
    local t = type(v)
    if t == "userdata" or t == "function" or t == "thread" then bad[#bad+1] = path .. "=" .. t end
    if t == "table" and not seen[v] and depth < 8 then
      seen[v] = true
      for k, x in pairs(v) do
        if type(k) ~= "string" and type(k) ~= "number" then bad[#bad+1] = path .. "[key]=" .. type(k) end
        walk(x, path .. "." .. tostring(k), depth + 1)
      end
    end
  end
  walk(ctx, "ctx", 0)
  return {matched = #bad == 0, message = table.concat(bad, ", ", 1, math.min(#bad, 10))}
end
'''

# What processing really passes (types observed on real bills 2026-12-17:
# baseline_variance is numpy.float64), plus the other numpy kinds other code
# paths could produce, plus a nested value.
NUMPY_META = {
    "baseline_variance": np.float64(4.25),
    "gas_pump_threshold": 3.5,
    "seal_x": np.float32(0.5),
    "seal_y": np.float32(-1.25),
    "seal_containment": np.float32(96.5),
    "series_year": np.str_("2017A"),
    "front_plate": "FW J 12",
    "back_plate": "345",
    "box_count": np.int64(3),
    "flagged": np.bool_(True),
    "nested": {"a": [np.int32(1), np.float32(2.5)], "b": {"c": np.float64(3.0)}},
}


@pytest.fixture(scope="module")
def engine():
    from dollar_detective.pattern_engine_v3 import PatternEngineV3
    with contextlib.redirect_stdout(io.StringIO()):
        return PatternEngineV3()


def test_every_pattern_context_is_plain_lua(engine):
    big = PatternSandbox(instruction_limit=2_000_000_000)  # walking ZIP_CODE etc. is long
    checked = 0
    for name, info in engine.lua_patterns.items():
        ctx = create_context("A12345678B", NUMPY_META)
        if getattr(info, "data", None) is not None:
            ctx["data"] = info.data
        if getattr(info, "data_by_key", None) is not None:
            ctx["data_by_key"] = info.data_by_key
        r = big.execute(WALKER, ctx)
        assert r.success, f"{name}: {r.error}"
        assert r.matched, f"{name}: Python objects reached Lua: {r.message}"
        checked += 1
    assert checked >= 100


def test_numpy_scalars_arrive_as_exact_lua_values():
    sb = PatternSandbox()
    script = r'''
    function match(ctx)
      local m = ctx.metadata
      local ok = type(m.seal_containment) == "number" and m.seal_containment == 96.5
        and type(m.box_count) == "number" and m.box_count == 3 and math.type(m.box_count) == "integer"
        and m.flagged == true and m.series_year == "2017A"
        and m.baseline_variance == 4.25 and m.nested.a[2] == 2.5 and m.nested.b.c == 3.0
        and m.seal_containment < 97
      return {matched = ok}
    end'''
    r = sb.execute(script, create_context("A12345678B", NUMPY_META))
    assert r.success and r.matched, r.error


@pytest.mark.parametrize("bad", [object(), Path("/tmp/x"), {1, 2}, b"bytes"])
def test_unknown_types_fail_closed(bad):
    sb = PatternSandbox()
    r = sb.execute("function match(ctx) return {matched=true} end",
                   create_context("A12345678B", {"weird": bad}))
    assert not r.success
    assert "Unsupported context value" in r.error and "ctx.metadata.weird" in r.error


def test_pattern_errors_are_logged_once(engine, monkeypatch):
    calls = []
    import dollar_detective.debug_logger as dl
    monkeypatch.setattr(dl, "dlog", lambda event, **kw: calls.append((event, kw)))
    engine.__dict__.pop("_reported_errors", None)
    for _ in range(3):
        engine._report_pattern_error("BROKEN", "Runtime error: boom")
    engine._report_pattern_error("BROKEN", "Runtime error: other")
    assert [c[1]["error"] for c in calls] == ["Runtime error: boom", "Runtime error: other"]
