"""Importing a .ddpat file: where it lands, and that "replace" really replaces.

Before 2026-12-19 an import always wrote into a library named after the file, so
replacing a pattern left the old copy behind and the file's NAME decided which of
the two was active.
"""
import json
import shutil
import zipfile
from pathlib import Path

import pytest

from dollar_detective import pattern_bundle as pb
from dollar_detective.pattern_engine_v3 import PatternEngineV3

REPO = Path(__file__).resolve().parent.parent


def lua(name, desc, data_file=""):
    body = ("return {matched = ctx.data_by_key[ctx.digits] ~= nil}" if data_file
            else "return {matched = true}")
    df = f"DataFile: {data_file}\n" if data_file else ""
    return (f'--[[\nPattern: {name}\nDisplayName: {name}\nDescription: {desc}\nTier: 5\n'
            f'Examples: ["12345678"]\n{df}--]]\nfunction match(ctx) {body} end\n')


def engine(root, files):
    pats = root / "patterns"
    shutil.copytree(REPO / "patterns" / "lib", pats / "lib")
    for rel, text in files.items():
        f = pats / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    return PatternEngineV3(patterns_dir=pats)


def ddpat(tmp_path, filename, files, names=("MYPAT",), **kw):
    """A .ddpat made by a separate "sender" install."""
    n = len(list(tmp_path.glob("sender*")))
    out = tmp_path / filename
    pb.export_bundle(engine(tmp_path / f"sender{n}", files), list(names), out, **kw)
    return out


def lua_files(eng):
    root = Path(eng.patterns_dir)
    return sorted(str(p.relative_to(root)) for p in root.glob("*/*.lua")
                  if p.parent.name != "lib")


@pytest.mark.parametrize("filename", ["from_ed.ddpat", "zebra.ddpat"])
@pytest.mark.parametrize("where", ["user", "other_lib"])
def test_replace_updates_the_existing_pattern_in_place(tmp_path, filename, where):
    f = ddpat(tmp_path, filename, {"user/mypat.lua": lua("MYPAT", "NEW")})
    # The recipient's file name differs on purpose: the match is by pattern name.
    eng = engine(tmp_path / "me", {f"{where}/renamed_file.lua": lua("MYPAT", "OLD")})
    r = pb.import_bundle(eng, f, overwrite=True)
    assert r["imported"] == ["MYPAT"] and r["library"] == where and not r["errors"]
    assert eng.lua_patterns["MYPAT"].description == "NEW"
    assert lua_files(eng) == [f"{where}/renamed_file.lua"]
    assert not eng.shadowed_patterns


def test_without_overwrite_yours_is_untouched(tmp_path):
    f = ddpat(tmp_path, "x.ddpat", {"user/mypat.lua": lua("MYPAT", "NEW")})
    eng = engine(tmp_path / "me", {"user/mypat.lua": lua("MYPAT", "OLD")})
    r = pb.import_bundle(eng, f)
    assert r["skipped"] == ["MYPAT"] and not r["imported"]
    assert eng.lua_patterns["MYPAT"].description == "OLD"


def test_new_single_pattern_goes_into_user_library(tmp_path):
    f = ddpat(tmp_path, "from_ed.ddpat", {"user/mypat.lua": lua("MYPAT", "NEW")})
    eng = engine(tmp_path / "me", {"core/a.lua": lua("A", "core")})
    r = pb.import_bundle(eng, f)
    assert r["library"] == "user" and eng.lua_patterns["MYPAT"].library == "user"
    assert lua_files(eng) == ["core/a.lua", "user/mypat.lua"]


def test_older_multi_pattern_file_still_gets_its_own_library(tmp_path):
    f = ddpat(tmp_path, "Eds Set.ddpat", {"user/a.lua": lua("A", "a"), "user/b.lua": lua("B", "b")},
              names=("A", "B"))
    eng = engine(tmp_path / "me", {})
    r = pb.import_bundle(eng, f)
    assert sorted(r["imported"]) == ["A", "B"] and r["library"] == "Eds Set"
    assert eng.removable_libraries() == ["Eds Set"]


def test_builtin_is_never_replaced_but_can_be_renamed(tmp_path):
    f = ddpat(tmp_path, "x.ddpat", {"user/mypat.lua": lua("MYPAT", "NEW")},
              pattern_labels={"MYPAT": "Ed's label"}, pattern_aka={"MYPAT": ["eds"]})
    eng = engine(tmp_path / "me", {"core/mypat.lua": lua("MYPAT", "BUILT-IN")})
    r = pb.import_bundle(eng, f, overwrite=True)
    assert r["builtin"] == ["MYPAT"] and not r["imported"]
    assert lua_files(eng) == ["core/mypat.lua"]

    new = pb.suggest_free_name(eng, "MYPAT")
    r = pb.import_bundle(eng, f, rename={"MYPAT": new})
    assert new == "MYPAT_2" and r["imported"] == [new]
    assert eng.lua_patterns["MYPAT"].description == "BUILT-IN"
    assert eng.lua_patterns[new].description == "NEW"
    # The label and aliases follow the new name, not the built-in.
    assert r["pattern_labels"] == {new: "Ed's label"} and r["pattern_aka"] == {new: ["eds"]}
    assert not eng.shadowed_patterns


def test_import_never_changes_another_patterns_data_file(tmp_path):
    f = ddpat(tmp_path, "x.ddpat", {"user/mypat.lua": lua("MYPAT", "NEW", "list.csv"),
                                    "user/list.csv": "serial\n22222222\n"})
    eng = engine(tmp_path / "me", {"user/mine.lua": lua("MINE", "mine", "list.csv"),
                                   "user/list.csv": "serial\n11111111\n"})
    r = pb.import_bundle(eng, f)
    assert not r["errors"]
    hit = lambda n, s: eng.execute_pattern(n, f"A{s}B").matched
    assert hit("MINE", "11111111") and not hit("MINE", "22222222")
    assert hit("MYPAT", "22222222") and not hit("MYPAT", "11111111")


@pytest.mark.parametrize("shared", [False, True])
def test_replacing_updates_its_data_file_unless_shared(tmp_path, shared):
    f = ddpat(tmp_path, "x.ddpat", {"user/mypat.lua": lua("MYPAT", "NEW", "list.csv"),
                                    "user/list.csv": "serial\n22222222\n"})
    files = {"user/mypat.lua": lua("MYPAT", "OLD", "list.csv"),
             "user/list.csv": "serial\n11111111\n"}
    if shared:
        files["user/mine.lua"] = lua("MINE", "mine", "list.csv")
    eng = engine(tmp_path / "me", files)
    pb.import_bundle(eng, f, overwrite=True)
    assert eng.execute_pattern("MYPAT", "A22222222B").matched
    csvs = sorted(p.name for p in (tmp_path / "me/patterns/user").glob("*.csv"))
    assert csvs == (["list.csv", "list_2.csv"] if shared else ["list.csv"])
    if shared:
        assert eng.execute_pattern("MINE", "A11111111B").matched


def test_unrelated_pattern_in_a_same_named_file_survives(tmp_path):
    f = ddpat(tmp_path, "x.ddpat", {"user/mypat.lua": lua("MYPAT", "NEW")})
    eng = engine(tmp_path / "me", {"user/mypat.lua": lua("SOMETHING_ELSE", "mine")})
    pb.import_bundle(eng, f, overwrite=True)
    assert eng.lua_patterns["SOMETHING_ELSE"].description == "mine"
    assert eng.lua_patterns["MYPAT"].description == "NEW"


def test_refuses_a_file_whose_label_and_contents_disagree(tmp_path):
    f = tmp_path / "odd.ddpat"
    with zipfile.ZipFile(f, "w") as z:
        z.writestr("patterns/x.lua", lua("SOMETHING_ELSE", "x"))
        z.writestr("manifest.json", json.dumps({"format": pb.BUNDLE_FORMAT, "patterns": [
            {"name": "MYPAT", "file": "patterns/x.lua"}]}))
    eng = engine(tmp_path / "me", {"user/mypat.lua": lua("MYPAT", "OLD")})
    r = pb.import_bundle(eng, f, overwrite=True)
    assert r["errors"] and not r["imported"]
    assert eng.lua_patterns["MYPAT"].description == "OLD"
