#!/usr/bin/env python3
"""Regenerate patterns/shipped_history.json: every .lua filename that has EVER
shipped in a built-in library (core and the retired Nicks / Essentials /
The Green Guide folders).

Why: on update, the Windows installer stashes the previous install's bundled
patterns/ tree so the app can rescue any USER patterns that older versions
wrongly saved into it (see dollar_detective/pattern_rescue.py). A file in the
stashed core folder is treated as the user's only if its name is not in the new
bundle AND not in this history -- so a pattern we culled between versions is not
resurrected as a "user" pattern.

Run after adding a core pattern (tests/test_pattern_rescue.py fails until the
current core files are all listed). Existing names are never dropped.

    python tools/update_shipped_history.py
"""
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "patterns" / "shipped_history.json"
LIBS = ("core", "Nicks", "Essentials", "The Green Guide")


def main() -> None:
    names = set()
    if OUT.exists():
        names |= set(json.loads(OUT.read_text(encoding="utf-8")).get("lua_files", []))
    log = subprocess.run(
        ["git", "log", "--all", "--name-only", "--format=", "--", "patterns/"],
        cwd=REPO, capture_output=True, text=True, check=True).stdout
    for line in log.splitlines():
        parts = line.strip().split("/")
        if len(parts) == 3 and parts[1] in LIBS and parts[2].endswith(".lua"):
            names.add(parts[2])
    for lib in LIBS:
        d = REPO / "patterns" / lib
        if d.is_dir():
            names |= {p.name for p in d.glob("*.lua")}
    OUT.write_text(json.dumps({
        "_comment": "Every .lua ever shipped in a built-in library. "
                    "Regenerate with tools/update_shipped_history.py.",
        "libraries": list(LIBS),
        "lua_files": sorted(names, key=str.lower),
    }, indent=1) + "\n", encoding="utf-8")
    print(f"{OUT.relative_to(REPO)}: {len(names)} names")


if __name__ == "__main__":
    main()
