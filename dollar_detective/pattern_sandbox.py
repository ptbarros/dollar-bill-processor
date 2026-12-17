"""
Pattern Sandbox - Secure Lua Execution Environment

Provides a sandboxed Lua runtime for executing pattern scripts safely.
Uses lupa library with whitelisted functions and execution limits.
"""

import time
from typing import Optional, Any
from dataclasses import dataclass, field


@dataclass
class LuaExecutionResult:
    """Result of executing a Lua pattern script."""
    success: bool
    matched: bool = False
    highlights: list = field(default_factory=list)
    connectors: list = field(default_factory=list)
    group_boxes: list = field(default_factory=list)  # Boxes spanning multiple digits
    message: str = ""
    error: str = ""
    execution_time_ms: float = 0.0
    debug_log: list = field(default_factory=list)  # Debug log entries from log() calls


# Exact builtin types that pass into Lua as plain Lua values (type(), not
# isinstance: a subclass such as numpy.float64 is converted explicitly instead).
_PLAIN = (str, bool, int, float)
_KEYS = (str, int)


class PatternSandbox:
    """
    Secure Lua execution environment for pattern scripts.

    Security features:
    - Whitelisted safe functions only (string, math, table, pairs, ipairs, etc.)
    - Blocked dangerous functions (os, io, loadfile, require, debug, etc.)
    - Instruction limit to prevent infinite loops (enforced via a Lua debug
      count hook installed around every execution; see MAX_INSTRUCTIONS)

    Usage:
        sandbox = PatternSandbox()
        result = sandbox.execute(script_code, ctx={
            'digits': '12344321',
            'full_serial': 'A12344321B',
            'metadata': {},
            'digit_list': [1, 2, 3, 4, 4, 3, 2, 1]
        })
    """

    # Maximum Lua VM instructions a single pattern may execute before it is
    # forcibly aborted. This is the guard against infinite loops in hand-edited
    # or AI-generated patterns freezing the app. Enforced by a debug count hook
    # installed around each run in run_sandboxed() (the script itself cannot
    # clear the hook: it runs in sandbox_env, which has no `debug`).
    #
    # Real patterns operate on an 8-digit serial and cost, at most, a few
    # thousand instructions even with helper calls, so this cap leaves a very
    # large margin while still stopping a runaway loop within a few ms.
    #
    # Measured 2026-09-16 across the whole library x 15 triggering serials: the
    # curated set (core/Nicks/Green Guide) tops out near ~1,600 instructions;
    # the heaviest pattern overall was the user pattern VAMPIRE_NOTE at ~28,000
    # (~71x under this cap). If this ever false-trips a legitimate pattern,
    # re-run that measurement first: a real pattern near the cap is the signal.
    MAX_INSTRUCTIONS = 2_000_000

    # How often (in VM instructions) the watchdog hook fires to check the
    # budget. Small enough to stop a loop promptly, large enough that the
    # per-hook overhead is negligible for legitimate patterns.
    INSTRUCTION_CHECK_INTERVAL = 50_000

    # Extra Lua memory a single run may allocate (on top of what is already in
    # use, e.g. a large DataFile table) before it is stopped. Real patterns use
    # kilobytes; this only exists so a hostile pattern doing
    # string.rep('x', 1e9) can't freeze the machine.
    MAX_RUN_MEMORY = 128 * 1024 * 1024

    # Safe Lua standard library functions
    SAFE_GLOBALS = {
        # Basic functions
        'assert', 'error', 'ipairs', 'pairs', 'next',
        'pcall', 'xpcall', 'select', 'tonumber', 'tostring',
        'type', 'unpack', 'rawequal', 'rawget', 'rawset',

        # Math library
        'math',

        # String library
        'string',

        # Table library
        'table',
    }

    # Functions that must be blocked for security
    BLOCKED_GLOBALS = {
        'os', 'io', 'loadfile', 'dofile', 'load', 'loadstring',
        'require', 'module', 'package', 'debug', 'coroutine',
        'collectgarbage', 'getfenv', 'setfenv', 'getmetatable',
        'setmetatable', 'rawset',  # rawset can bypass metatables
        '_G',  # Direct access to global table
    }

    def __init__(self, instruction_limit: int = None, check_interval: int = None):
        """
        Initialize the sandbox.

        Args:
            instruction_limit: Max Lua VM instructions per run before the
                pattern is aborted (default: MAX_INSTRUCTIONS).
            check_interval: How often (in instructions) the watchdog hook fires
                (default: INSTRUCTION_CHECK_INTERVAL).
        """
        self.instruction_limit = instruction_limit or self.MAX_INSTRUCTIONS
        self.check_interval = check_interval or self.INSTRUCTION_CHECK_INTERVAL
        self._lua = None
        self._helpers_loaded = False
        # Cache of id(payload) -> (payload, converted Lua table) for immutable
        # DataFile data, so a large table (e.g. ZIP_CODE's ~32k rows) is built
        # once per sandbox runtime instead of on every execute().
        self._lua_convert_cache = {}

    def _get_lua(self):
        """Get or create the Lua runtime with sandboxed environment."""
        if self._lua is None:
            try:
                from lupa import LuaRuntime
            except ImportError:
                raise ImportError(
                    "lupa is required for Lua pattern scripts. "
                    "Install with: pip install lupa"
                )

            # register_eval/register_builtins=False: no `python.eval` or
            # `python.builtins` bridge in the Lua state at all, so even a bug
            # that let code run outside sandbox_env could not reach Python.
            # max_memory=0 turns on memory accounting (unlimited until a run
            # sets its own cap via set_max_memory; see execute()).
            self._lua = LuaRuntime(
                unpack_returned_tuples=True,
                attribute_filter=self._attribute_filter,
                register_eval=False,
                register_builtins=False,
                max_memory=0,
            )

            # Set up sandboxed environment
            self._setup_sandbox()

        return self._lua

    def _attribute_filter(self, obj, attr_name, is_setting):
        """Filter attribute access for security."""
        # Block access to private/dunder attributes
        if attr_name.startswith('_'):
            raise AttributeError(f"Access to '{attr_name}' is not allowed")
        return attr_name

    def _setup_sandbox(self):
        """Configure the Lua environment with safe functions only."""
        lua = self._lua
        g = lua.globals()

        # Create a restricted environment table
        lua.execute("""
            -- Nothing in this runtime needs the lupa `python` helper table;
            -- drop it so there is no Python handle anywhere in Lua.
            python = nil

            -- Instruction watchdog state, shared by run_sandboxed and the
            -- sandbox's pcall/xpcall wrappers. These are locals of this master
            -- chunk: the user script (which runs in sandbox_env, no `debug`)
            -- can neither see nor reset them.
            local __budget, __limit, __interval = 0, 2000000, 50000
            local __tripped = false
            local LIMIT_MSG = "__INSTRUCTION_LIMIT__"
            local raw_pcall, raw_xpcall, raw_error = pcall, xpcall, error
            local pack, unpack_ = table.pack, table.unpack

            local function __hook()
                __budget = __budget + __interval
                if __budget > __limit then
                    __tripped = true
                    raw_error(LIMIT_MSG, 0)
                end
            end
            function __arm(limit, interval)
                __limit = limit or 2000000
                __interval = interval or 50000
                __budget = 0
                __tripped = false
                debug.sethook(__hook, "", __interval)
            end
            function __disarm() debug.sethook() end

            -- Create sandboxed environment
            sandbox_env = {}

            -- Copy safe globals
            sandbox_env.assert = assert
            sandbox_env.error = error
            sandbox_env.ipairs = ipairs
            sandbox_env.pairs = pairs
            sandbox_env.next = next
            -- pcall/xpcall that cannot swallow the watchdog: once the
            -- instruction limit has tripped, any protected call re-raises it,
            -- so `while true do pcall(function() while true do end end) end`
            -- still stops instead of looping forever.
            sandbox_env.pcall = function(f, ...)
                local r = pack(raw_pcall(f, ...))
                if __tripped then raw_error(LIMIT_MSG, 0) end
                return unpack_(r, 1, r.n)
            end
            sandbox_env.xpcall = function(f, handler, ...)
                local r = pack(raw_xpcall(f, function(e)
                    if __tripped then return e end
                    return handler(e)
                end, ...))
                if __tripped then raw_error(LIMIT_MSG, 0) end
                return unpack_(r, 1, r.n)
            end
            sandbox_env.select = select
            sandbox_env.tonumber = tonumber
            sandbox_env.tostring = tostring
            sandbox_env.type = type
            sandbox_env.unpack = unpack or table.unpack
            sandbox_env.rawequal = rawequal
            sandbox_env.rawget = rawget

            -- Copy safe libraries (as copies, not references)
            sandbox_env.math = {}
            for k, v in pairs(math) do
                sandbox_env.math[k] = v
            end

            sandbox_env.string = {}
            for k, v in pairs(string) do
                sandbox_env.string[k] = v
            end

            sandbox_env.table = {}
            for k, v in pairs(table) do
                sandbox_env.table[k] = v
            end

            -- Add print as a no-op (scripts shouldn't print)
            sandbox_env.print = function(...) end

            -- Helper to serialize a value for logging
            local function serialize_value(v, depth)
                depth = depth or 0
                if depth > 3 then return "..." end

                if type(v) == "table" then
                    local parts = {}
                    local is_array = true
                    local max_index = 0

                    -- Check if it's an array
                    for k, _ in pairs(v) do
                        if type(k) ~= "number" or k < 1 or math.floor(k) ~= k then
                            is_array = false
                            break
                        end
                        if k > max_index then max_index = k end
                    end

                    if is_array and max_index > 0 then
                        -- Array format
                        for i = 1, max_index do
                            table.insert(parts, serialize_value(v[i], depth + 1))
                        end
                        return "{" .. table.concat(parts, ", ") .. "}"
                    else
                        -- Dict format
                        for k, val in pairs(v) do
                            local key_str = tostring(k)
                            table.insert(parts, key_str .. "=" .. serialize_value(val, depth + 1))
                        end
                        return "{" .. table.concat(parts, ", ") .. "}"
                    end
                else
                    return tostring(v)
                end
            end

            -- Shared tables in sandbox_env (string, math, table, and any tables
            -- helpers.lua defines such as COLORS) are handed to each run as a
            -- fresh shallow copy, so one pattern assigning e.g.
            -- `string.find = ...` can't change what every later pattern sees.
            -- Helper functions keep using the pristine originals in sandbox_env.
            local __table_keys = {}
            function __refresh_table_keys()
                __table_keys = {}
                for k, v in pairs(sandbox_env) do
                    if type(v) == "table" then __table_keys[#__table_keys + 1] = k end
                end
            end
            local function __fresh_env()
                local env = setmetatable({}, {__index = sandbox_env})
                for i = 1, #__table_keys do
                    local k = __table_keys[i]
                    local copy = {}
                    for kk, vv in pairs(sandbox_env[k]) do copy[kk] = vv end
                    env[k] = copy
                end
                return env
            end
            __refresh_table_keys()

            -- Compile-only syntax check. The code arrives as a Lua string
            -- value and is never pasted into Lua source, so its text cannot
            -- break out of anything.
            function __check_syntax(code)
                local fn, err = load(code, "pattern", "t", {})
                if fn then return true, nil end
                return false, err
            end

            -- Load helpers.lua into sandbox_env (same rules as a pattern:
            -- text only, sandbox globals only, watchdog armed).
            function __load_helpers(code, inst_limit, check_interval)
                local fn, err = load(code, "helpers", "t", sandbox_env)
                if not fn then return false, tostring(err) end
                __arm(inst_limit, check_interval)
                local ok, e = raw_pcall(fn)
                __disarm()
                __refresh_table_keys()
                if not ok then return false, tostring(e) end
                return true, nil
            end

            -- Compile a pattern once for a tight loop (odds sweep): returns
            -- a function(ctx) -> bool that runs match() in a sandboxed env
            -- with the watchdog re-armed per call. Same restrictions as
            -- run_sandboxed, minus the per-call env rebuild.
            function __compile_bool(code, inst_limit, check_interval)
                local env = __fresh_env()
                env.log = function(...) end
                local fn, err = load(code, "pattern", "t", env)
                if not fn then return nil, "Syntax error: " .. tostring(err) end
                __arm(inst_limit, check_interval)
                local ok, e = raw_pcall(fn)
                __disarm()
                if not ok then
                    if __tripped then return nil, "Pattern stopped: it ran too long" end
                    return nil, "Load error: " .. tostring(e)
                end
                local m = env.match
                if type(m) ~= "function" then
                    return nil, "Pattern must define a match(ctx) function"
                end
                local wrapped = function(c)
                    __arm(inst_limit, check_interval)
                    local ok2, r = raw_pcall(m, c)
                    __disarm()
                    if not ok2 then
                        if __tripped then raw_error("Pattern stopped: it ran too long", 0) end
                        raw_error(r, 0)
                    end
                    return (type(r) == "table" and r.matched) and true or false
                end
                return wrapped, nil
            end

            -- Helper to run code in sandbox
            function run_sandboxed(code, ctx, debug_enabled, inst_limit, check_interval)
                -- Instruction watchdog: see __arm/__hook above. run_sandboxed
                -- runs in the master context (it has `debug`); the user script
                -- runs in an env without it, so it cannot disarm the hook, and
                -- the sandbox pcall/xpcall re-raise once the limit trips.
                local function __is_limit(msg)
                    return __tripped or (type(msg) == "string"
                        and msg:find("__INSTRUCTION_LIMIT__", 1, true) ~= nil)
                end

                -- Create fresh environment for this execution
                local env = __fresh_env()

                -- Inject context
                env.ctx = ctx

                -- Create per-execution debug log
                local debug_log = {}

                -- Create log function (only functional when debug_enabled)
                if debug_enabled then
                    env.log = function(...)
                        local args = {...}
                        local parts = {}
                        for i, v in ipairs(args) do
                            table.insert(parts, serialize_value(v))
                        end
                        table.insert(debug_log, table.concat(parts, " "))
                    end
                else
                    -- No-op when debug disabled
                    env.log = function(...) end
                end

                -- Load and run the code
                local fn, err = load(code, "pattern", "t", env)
                if not fn then
                    return {success = false, error = "Syntax error: " .. tostring(err), debug_log = debug_log}
                end

                -- Execute to define the match function (chunk body could loop)
                __arm(inst_limit, check_interval)
                local ok, result = raw_pcall(fn)
                __disarm()
                if not ok then
                    if __is_limit(result) then
                        return {success = false, error = "Pattern stopped: it ran too long (possible infinite loop - check for a loop that never ends)", debug_log = debug_log}
                    end
                    return {success = false, error = "Load error: " .. tostring(result), debug_log = debug_log}
                end

                -- Call the match function
                if type(env.match) ~= "function" then
                    return {success = false, error = "Pattern must define a match(ctx) function", debug_log = debug_log}
                end

                __arm(inst_limit, check_interval)
                ok, result = raw_pcall(env.match, ctx)
                __disarm()
                if not ok then
                    if __is_limit(result) then
                        return {success = false, error = "Pattern stopped: it ran too long (possible infinite loop - check for a loop that never ends)", debug_log = debug_log}
                    end
                    return {success = false, error = "Runtime error: " .. tostring(result), debug_log = debug_log}
                end

                -- Validate result
                if type(result) ~= "table" then
                    return {success = false, error = "match() must return a table", debug_log = debug_log}
                end

                result.success = true
                result.debug_log = debug_log
                return result
            end
        """)

    def load_helpers(self, helpers_code: str) -> bool:
        """
        Load helper functions into the sandbox environment.

        Args:
            helpers_code: Lua code defining helper functions

        Returns:
            True if helpers loaded successfully
        """
        lua = self._get_lua()

        try:
            ok, err = lua.globals()['__load_helpers'](
                helpers_code, self.instruction_limit, self.check_interval)
            if not ok:
                return False
            self._helpers_loaded = True
            return True
        except Exception:
            return False

    def compile_bool(self, script: str):
        """Compile `script` once and return a Python-callable f(lua_ctx) -> bool
        that runs its match() inside this sandbox (watchdog armed per call).

        For tight loops such as the exact-odds sweep, where execute()'s per-call
        conversion would be far too slow. Raises RuntimeError on a load error.
        Use make_ctx_builder() for the matching ctx factory."""
        lua = self._get_lua()
        fn, err = lua.globals()['__compile_bool'](
            script, self.instruction_limit, self.check_interval)
        if fn is None:
            raise RuntimeError(str(err))
        self._lua.set_max_memory(self.MAX_RUN_MEMORY, total=False)
        return fn

    def make_ctx_builder(self):
        """A Lua function(n) -> ctx table for serial number n (digits only,
        empty metadata), built in this sandbox's runtime."""
        return self._get_lua().eval(
            "function(n)"
            "  local s = string.format('%08d', n)"
            "  local dl = {}"
            "  for i=1,8 do dl[i] = tonumber(string.sub(s,i,i)) end"
            "  return {digits=s, full_serial=s, digit_list=dl, metadata={}}"
            "end"
        )

    def execute(self, script: str, ctx: dict, debug: bool = False) -> LuaExecutionResult:
        """
        Execute a pattern script in the sandbox.

        Args:
            script: The Lua pattern script code
            ctx: Context dict with digits, full_serial, metadata, digit_list
            debug: If True, enable log() function to collect debug messages

        Returns:
            LuaExecutionResult with match status and visualization data
        """
        start_time = time.time()

        try:
            lua = self._get_lua()
        except ImportError as e:
            return LuaExecutionResult(
                success=False,
                error=str(e)
            )

        # Convert Python ctx to Lua-friendly format. Conversion (e.g. a large
        # DataFile table, built once and cached) runs uncapped; only the
        # pattern's own run is held to MAX_RUN_MEMORY on top of that.
        lua.set_max_memory(0)
        try:
            lua_ctx = self._python_to_lua(ctx)
        except TypeError as e:
            return LuaExecutionResult(success=False, error=f"Unsupported context value: {e}")
        lua.set_max_memory(self.MAX_RUN_MEMORY, total=False)

        try:
            # Get the sandboxed runner
            run_sandboxed = lua.globals()['run_sandboxed']

            # Execute with debug flag + instruction watchdog limits
            result = run_sandboxed(
                script, lua_ctx, debug,
                self.instruction_limit, self.check_interval,
            )

            execution_time = (time.time() - start_time) * 1000

            # Convert Lua result back to Python
            return self._lua_result_to_python(result, execution_time)

        except Exception as e:
            execution_time = (time.time() - start_time) * 1000
            return LuaExecutionResult(
                success=False,
                error=f"Execution error: {str(e)}",
                execution_time_ms=execution_time
            )

    def _python_to_lua(self, ctx: dict) -> Any:
        """Convert Python context dict to Lua table."""
        lua = self._get_lua()

        # Create Lua table
        lua_table = lua.table_from({
            'digits': ctx.get('digits', ''),
            'full_serial': ctx.get('full_serial', ''),
        })

        # Add digit_list as Lua array (1-indexed)
        digit_list = ctx.get('digit_list', [])
        if digit_list:
            lua_table['digit_list'] = self._convert_to_lua(digit_list, 'ctx.digit_list')

        # Add metadata. Converted all the way down (table_from alone converts only
        # the top level, so a nested value would reach Lua as a live Python object).
        metadata = ctx.get('metadata', {})
        if metadata:
            lua_table['metadata'] = self._convert_to_lua(metadata, 'ctx.metadata')

        # Add external data if present (from DataFile)
        data = ctx.get('data')
        if data is not None:
            lua_table['data'] = self._convert_to_lua_cached(data)

        data_by_key = ctx.get('data_by_key')
        if data_by_key is not None:
            lua_table['data_by_key'] = self._convert_to_lua_cached(data_by_key)

        return lua_table

    def _convert_to_lua(self, obj: Any, path: str = 'value') -> Any:
        """Convert a Python value into plain Lua values, all the way down.

        Nothing the pattern can see may be a live Python object: lupa's
        attribute_filter can be bypassed (lupa 2.6, PYSEC-2026-2613), so the
        sandbox must never hand Lua a Python handle at all. Builtin
        str/int/float/bool/None pass through; numpy scalars (the image
        analysis produces numpy.float64, and other paths can produce float32 /
        int64 / bool_, which lupa would otherwise pass as Python objects) are
        converted exactly with .item(); dicts/lists/tuples are converted
        recursively. Anything else raises TypeError -- fail closed and say
        where, rather than guess and give a pattern wrong input."""
        if obj is None or type(obj) in _PLAIN:
            return obj
        if type(obj).__module__ == 'numpy' and getattr(obj, 'shape', None) == ():
            return self._convert_to_lua(obj.item(), path)
        lua = self._get_lua()
        if isinstance(obj, dict):
            # Fast path (every pattern run converts ctx.metadata): a flat dict of
            # plain keys and values needs no per-value work.
            if all(type(k) in _KEYS and (v is None or type(v) in _PLAIN)
                   for k, v in obj.items()):
                return lua.table_from(obj)
            out = {}
            for k, v in obj.items():
                if type(k) not in _KEYS:
                    raise TypeError(f"{path}: key {k!r} is a {type(k).__name__}, not str/int")
                # Inline the common cases (plain value, numpy scalar) -- this runs
                # for every pattern on every bill.
                if v is None or type(v) in _PLAIN:
                    out[k] = v
                elif type(v).__module__ == 'numpy' and getattr(v, 'shape', None) == () \
                        and type(v.item()) in _PLAIN:
                    out[k] = v.item()
                else:
                    out[k] = self._convert_to_lua(v, f"{path}.{k}")
            return lua.table_from(out)
        if isinstance(obj, (list, tuple)):
            if all(v is None or type(v) in _PLAIN for v in obj):
                return lua.table_from(list(obj))
            return lua.table_from([self._convert_to_lua(v, f"{path}[{i}]")
                                   for i, v in enumerate(obj)])
        raise TypeError(f"{path} is a {type(obj).__module__}.{type(obj).__name__}; "
                        "patterns only receive text, numbers, true/false and tables")

    def _convert_to_lua_cached(self, obj: Any) -> Any:
        """Convert an immutable DataFile payload to a Lua table once and reuse it.

        DataFile-backed patterns (e.g. ZIP_CODE, ~32k rows) pass the same dict/list
        loaded at startup on every execute(). Rebuilding it into fresh Lua tables
        each call dominated matching time. The payload is immutable after load and
        each sandbox owns exactly one Lua runtime, so we build it once per
        (sandbox, object) and reuse it. The cache holds the object, so its id()
        can't be reused by a different object while the table is live.
        """
        key = id(obj)
        cached = self._lua_convert_cache.get(key)
        if cached is not None and cached[0] is obj:
            return cached[1]
        lua_obj = self._convert_to_lua(obj)
        self._lua_convert_cache[key] = (obj, lua_obj)
        return lua_obj

    def _lua_result_to_python(self, lua_result, execution_time: float) -> LuaExecutionResult:
        """Convert Lua result table to Python LuaExecutionResult."""
        try:
            # Helper to safely get value from Lua table
            def get_lua_value(table, key, default=None):
                try:
                    val = table[key]
                    return val if val is not None else default
                except (KeyError, TypeError, IndexError):
                    return default

            # Extract debug_log (available in both success and error cases)
            debug_log = []
            debug_log_table = get_lua_value(lua_result, 'debug_log')
            if debug_log_table:
                debug_log = self._lua_table_to_list(debug_log_table)
                # Ensure all entries are strings
                debug_log = [str(entry) for entry in debug_log]

            # Check for errors first
            success = get_lua_value(lua_result, 'success', False)
            if not success:
                error_msg = get_lua_value(lua_result, 'error', 'Unknown error')
                return LuaExecutionResult(
                    success=False,
                    error=str(error_msg) if error_msg else 'Unknown error',
                    execution_time_ms=execution_time,
                    debug_log=debug_log
                )

            # Extract matched status
            matched = bool(get_lua_value(lua_result, 'matched', False))

            # Extract highlights
            highlights = []
            highlights_table = get_lua_value(lua_result, 'highlights')
            if highlights_table:
                highlights = self._lua_table_to_list(highlights_table)

            # Extract connectors
            connectors = []
            connectors_table = get_lua_value(lua_result, 'connectors')
            if connectors_table:
                connectors = self._lua_table_to_list(connectors_table)

            # Extract group_boxes (boxes spanning multiple digits)
            group_boxes = []
            group_boxes_table = get_lua_value(lua_result, 'group_boxes')
            if group_boxes_table:
                group_boxes = self._lua_table_to_list(group_boxes_table)

            # Extract message
            message_val = get_lua_value(lua_result, 'message', '')
            message = str(message_val) if message_val else ""

            return LuaExecutionResult(
                success=True,
                matched=matched,
                highlights=highlights,
                connectors=connectors,
                group_boxes=group_boxes,
                message=message,
                execution_time_ms=execution_time,
                debug_log=debug_log
            )

        except Exception as e:
            return LuaExecutionResult(
                success=False,
                error=f"Result parsing error: {str(e)}",
                execution_time_ms=execution_time
            )

    def _lua_table_to_list(self, lua_table) -> list:
        """Convert a Lua table (array) to Python list."""
        result = []
        try:
            # Lua arrays are 1-indexed
            i = 1
            while True:
                try:
                    item = lua_table[i]
                    if item is None:
                        break
                    # Convert nested tables
                    if hasattr(item, '__getitem__') and not isinstance(item, str):
                        item = self._lua_table_to_dict(item)
                    result.append(item)
                    i += 1
                except (KeyError, TypeError):
                    break
        except Exception:
            pass
        return result

    def _lua_table_to_dict(self, lua_table) -> dict:
        """Convert a Lua table to Python dict."""
        result = {}
        try:
            # Try to iterate as dict
            for k, v in lua_table.items() if hasattr(lua_table, 'items') else []:
                if hasattr(v, '__getitem__') and not isinstance(v, str):
                    # Check if it's array-like (consecutive integer keys starting at 1)
                    if self._is_lua_array(v):
                        v = self._lua_table_to_list(v)
                    else:
                        v = self._lua_table_to_dict(v)
                result[k] = v
        except Exception:
            # Fallback: try direct key access for known fields
            for key in ['positions', 'color', 'label', 'from', 'to', 'style']:
                try:
                    if key in lua_table:
                        val = lua_table[key]
                        if hasattr(val, '__getitem__') and not isinstance(val, str):
                            val = self._lua_table_to_list(val)
                        result[key] = val
                except (KeyError, TypeError):
                    pass
        return result

    def _is_lua_array(self, lua_table) -> bool:
        """Check if a Lua table is array-like."""
        try:
            return lua_table[1] is not None
        except (KeyError, TypeError, IndexError):
            return False

    def validate_syntax(self, script: str) -> tuple:
        """
        Validate Lua script syntax without executing.

        Returns:
            (is_valid, error_message)
        """
        try:
            lua = self._get_lua()

            # Compile only. The script is passed as a value, never formatted
            # into Lua source (that let a script containing `]=]` escape).
            ok, err = lua.globals()['__check_syntax'](script)
            if ok:
                return (True, None)
            return (False, str(err))

        except Exception as e:
            return (False, str(e))

    def test_security(self) -> dict:
        """
        Run security tests to verify sandbox isolation.

        Returns:
            Dict with test results
        """
        results = {}

        # Test blocked functions
        blocked_tests = [
            ("os.execute('echo pwned')", "os.execute"),
            ("io.open('/etc/passwd')", "io.open"),
            ("loadfile('evil.lua')", "loadfile"),
            ("require('socket')", "require"),
            ("debug.getinfo(1)", "debug"),
            ("_G.os", "_G access"),
        ]

        for code, name in blocked_tests:
            script = f"""
            function match(ctx)
                local result = {code}
                return {{matched = true}}
            end
            """
            result = self.execute(script, {'digits': '12345678'})
            results[name] = {
                'blocked': not result.success or 'error' in result.error.lower() or 'nil' in str(result),
                'error': result.error if result.error else 'Executed (security breach!)'
            }

        return results


def create_context(serial: str, metadata: dict = None) -> dict:
    """
    Create a context dict for pattern execution.

    Args:
        serial: Full serial number (e.g., 'A12344321B')
        metadata: Optional metadata dict

    Returns:
        Context dict with digits, full_serial, metadata, digit_list
    """
    from datetime import date

    # Build metadata with current date defaults
    # numpy scalars (the image analysis yields numpy.float64) become plain
    # Python numbers here, once per bill, so the per-pattern conversion in
    # PatternSandbox._convert_to_lua takes its fast path ~170 times per bill.
    meta = {k: (v.item() if type(v).__module__ == 'numpy' and getattr(v, 'shape', None) == ()
                else v)
            for k, v in (metadata or {}).items()}
    today = date.today()
    meta.setdefault('current_year', today.year)
    meta.setdefault('current_month', today.month)
    meta.setdefault('current_day', today.day)

    # Extract numeric digits
    digits = ''.join(c for c in serial if c.isdigit())

    # Create digit list as integers
    digit_list = [int(d) for d in digits] if digits else []

    return {
        'digits': digits,
        'full_serial': serial,
        'metadata': meta,
        'digit_list': digit_list
    }


# =============================================================================
# TEST
# =============================================================================

if __name__ == "__main__":
    print("Pattern Sandbox - Security Test")
    print("=" * 60)

    sandbox = PatternSandbox()

    # Test basic pattern execution
    radar_script = """
    function match(ctx)
        local rev = string.reverse(ctx.digits)
        if ctx.digits ~= rev then
            return {matched = false}
        end

        local colors = {"orange", "coral", "gold", "salmon"}
        local highlights = {}
        local connectors = {}

        for i = 0, 3 do
            local j = 7 - i
            table.insert(highlights, {positions = {i, j}, color = colors[i+1]})
            table.insert(connectors, {from = i, to = j, color = colors[i+1], style = "arc"})
        end

        return {matched = true, highlights = highlights, connectors = connectors}
    end
    """

    ctx = create_context("A12344321B")
    result = sandbox.execute(radar_script, ctx)

    print(f"\nRADAR pattern test:")
    print(f"  Input: {ctx['digits']}")
    print(f"  Matched: {result.matched}")
    print(f"  Highlights: {len(result.highlights)}")
    print(f"  Connectors: {len(result.connectors)}")
    print(f"  Execution time: {result.execution_time_ms:.2f}ms")

    # Test non-matching
    ctx2 = create_context("A12345678B")
    result2 = sandbox.execute(radar_script, ctx2)
    print(f"\nNon-radar test:")
    print(f"  Input: {ctx2['digits']}")
    print(f"  Matched: {result2.matched}")

    # Security tests
    print("\n" + "=" * 60)
    print("Security Tests:")
    security_results = sandbox.test_security()
    for test_name, test_result in security_results.items():
        status = "BLOCKED" if test_result['blocked'] else "FAILED!"
        print(f"  {test_name}: {status}")

    print("\n" + "=" * 60)
    print("Syntax validation test:")

    # Valid syntax
    valid, err = sandbox.validate_syntax("function match(ctx) return {matched=true} end")
    print(f"  Valid script: {'OK' if valid else f'ERROR: {err}'}")

    # Invalid syntax
    valid, err = sandbox.validate_syntax("function match(ctx return {matched=true} end")
    print(f"  Invalid script: {'ERROR' if not valid else 'Unexpectedly OK'}: {err}")
