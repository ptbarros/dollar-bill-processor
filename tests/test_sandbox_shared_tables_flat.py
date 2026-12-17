"""Every table shared with patterns must be flat.

Each pattern run gets a fresh SHALLOW copy of the shared tables (string, math,
table, and helper tables like COLORS), so a pattern that writes `COLORS.x = ...`
only changes its own copy. A nested table inside one of them would be shared
by reference, and one pattern could then change what the next one sees. None
exists today; this test fails if one is ever added, so the copy can be made
deep at that point. (Raised by an outside AI audit, 2026-12-17.)
"""
from dollar_detective.pattern_engine_v3 import PatternEngineV3


def _sandbox():
    # The engine's sandbox, with the real helpers.lua loaded.
    sb = PatternEngineV3().sandbox
    assert sb._get_lua().eval("type(sandbox_env.COLORS)") == "table", "helpers not loaded"
    return sb


def test_no_nested_tables_in_shared_env():
    sb = _sandbox()
    sb.execute('function match(ctx) return {matched=false} end',
               {"digits": "12345678", "full_serial": "A12345678B"})
    lua = sb._get_lua()
    nested = lua.execute("""
        local found = {}
        for k, v in pairs(sandbox_env) do
            if type(v) == "table" then
                for kk, vv in pairs(v) do
                    if type(vv) == "table" then found[#found + 1] = k .. "." .. tostring(kk) end
                end
            end
        end
        return table.concat(found, ", ")
    """)
    assert nested == "", f"nested shared tables (shallow copy won't isolate them): {nested}"


def test_a_pattern_cannot_change_shared_tables_for_the_next():
    sb = _sandbox()
    ctx = {"digits": "12345678", "full_serial": "A12345678B"}
    sb.execute('function match(ctx) COLORS.orange = "black"; string.rep = nil; '
               'return {matched=false} end', ctx)
    r = sb.execute('function match(ctx) return {matched = (COLORS.orange == "orange" '
                   'and string.rep("a", 2) == "aa")} end', ctx)
    assert r.success and r.matched, r.error
