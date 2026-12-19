"""A pattern can't change the lookup data another pattern sees.

The sandbox caches each DataFile payload as one Lua table (for speed), and Lua
tables are mutable. That is only safe because the engine loads a DataFile
separately for every pattern, even when two patterns name the same CSV. So the
worst a pattern can do is change its OWN data, which it controls anyway.
An outside audit (ChatGPT on the audit pack, 2026-12-17) asked about this;
this test pins it down.
"""
import shutil
from pathlib import Path

from dollar_detective.pattern_engine_v3 import PatternEngineV3

REPO = Path(__file__).resolve().parent.parent

HEADER = """--[[
Pattern: {name}
DisplayName: {name}
Description: test
Tier: 5
Examples: ["12345678"]
DataFile: shared.csv
--]]
"""

VANDAL = HEADER.format(name="VANDAL") + """
function match(ctx)
    ctx.data_by_key["12345678"] = {value = "12345678"}
    if ctx.data then ctx.data[1] = {value = "12345678"} end
    return {matched = false}
end
"""

VICTIM = HEADER.format(name="VICTIM") + """
function match(ctx)
    return {matched = ctx.data_by_key[ctx.digits] ~= nil}
end
"""


def _engine(tmp_path):
    pdir = tmp_path / "patterns"
    shutil.copytree(REPO / "patterns" / "lib", pdir / "lib")
    core = pdir / "core"
    core.mkdir()
    (core / "shared.csv").write_text("value\n11111111\n")
    (core / "vandal.lua").write_text(VANDAL)
    (core / "victim.lua").write_text(VICTIM)
    return PatternEngineV3(patterns_dir=pdir)


def test_each_pattern_gets_its_own_data_object(tmp_path):
    eng = _engine(tmp_path)
    a, b = eng.lua_patterns["VANDAL"], eng.lua_patterns["VICTIM"]
    assert a.data_by_key is not None and b.data_by_key is not None
    assert a.data_by_key is not b.data_by_key
    assert a.data is not b.data


def test_one_pattern_writing_its_data_does_not_reach_another(tmp_path):
    eng = _engine(tmp_path)
    run = eng.execute_pattern
    assert run("VICTIM", "A11111111B").matched           # sanity: data works
    assert not run("VICTIM", "A12345678B").matched
    assert run("VANDAL", "A12345678B").success          # vandal writes its table
    assert not run("VICTIM", "A12345678B").matched       # victim unaffected
    assert run("VICTIM", "A11111111B").matched
