"""Backups include every user-side pattern library, not just the flat 'user'
folder, and restore can't be steered into shipped/helper folders."""
import json
import zipfile

from dollar_detective.backup_manager import MANIFEST_NAME, create_backup, restore_backup


def _tree(root):
    p = root / "patterns"
    files = {
        "user/a.lua": "-- a",
        "pt/b.lua": "-- b",
        "pt/b.csv": "key,value\n",
        "Green Guide/sub/c.lua": "-- c",
        "core/shipped.lua": "-- shipped",
        "lib/helpers.lua": "-- helpers",
        "data/x.csv": "x",
    }
    for rel, text in files.items():
        f = p / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    return p


def test_backup_includes_add_on_libraries_only(tmp_path):
    p = _tree(tmp_path / "src")
    zp = tmp_path / "b.zip"
    m = create_backup(zp, ["patterns"], data_dir=tmp_path / "data", patterns_dir=p / "user")
    names = set(zipfile.ZipFile(zp).namelist())
    assert "data/patterns/user/a.lua" in names
    assert "data/patterns/libraries/pt/b.lua" in names
    assert "data/patterns/libraries/pt/b.csv" in names
    assert "data/patterns/libraries/Green Guide/sub/c.lua" in names
    assert not any("/core/" in n or "/lib/" in n or "/data/x.csv" in n for n in names)
    assert m["categories"]["patterns"]["count"] == 4


def test_restore_recreates_libraries_beside_user_folder(tmp_path):
    p = _tree(tmp_path / "src")
    zp = tmp_path / "b.zip"
    create_backup(zp, ["patterns"], data_dir=tmp_path / "data", patterns_dir=p / "user")
    dest = tmp_path / "new_pc" / "patterns" / "user"
    report = restore_backup(zp, ["patterns"], data_dir=tmp_path / "data2", patterns_dir=dest)
    assert (dest / "a.lua").read_text() == "-- a"
    assert (dest.parent / "pt" / "b.csv").exists()
    assert (dest.parent / "Green Guide" / "sub" / "c.lua").exists()
    assert "pt" in report["patterns"]


def test_restore_refuses_reserved_and_escaping_library_paths(tmp_path):
    zp = tmp_path / "evil.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr(MANIFEST_NAME, json.dumps({"categories": {"patterns": 1}}))
        z.writestr("data/patterns/libraries/core/evil.lua", "x")
        z.writestr("data/patterns/libraries/LIB/helpers.lua", "x")
        z.writestr("data/patterns/libraries/pt/../../escaped.lua", "x")
        z.writestr("data/patterns/libraries/../escaped2.lua", "x")
        z.writestr("data/patterns/libraries/ok/fine.lua", "-- fine")
    dest = tmp_path / "pc" / "patterns" / "user"
    restore_backup(zp, ["patterns"], data_dir=tmp_path / "d", patterns_dir=dest)
    root = dest.parent
    assert (root / "ok" / "fine.lua").exists()
    assert not (root / "core").exists() and not (root / "LIB").exists()
    assert not (tmp_path / "pc" / "escaped.lua").exists()
    assert not (root / "escaped.lua").exists() and not (tmp_path / "pc" / "escaped2.lua").exists()
