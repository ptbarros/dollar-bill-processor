"""The star-note data that actually ships: BEP reports + uspapermoney charts +
hand-added printings. (test_star_notes.py covers the logic on synthetic data.)"""
import re
import subprocess
from pathlib import Path

import pytest

from dollar_detective import star_notes as sn

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "patterns" / "data" / "star_notes"


@pytest.fixture(autouse=True)
def shipped_only(monkeypatch, tmp_path):
    monkeypatch.setattr(sn, "data_dir", lambda: DATA)
    monkeypatch.setattr(sn, "user_extra_file", lambda: tmp_path / "no-user-extra.csv")
    sn.reload_data()
    yield
    sn.reload_data()


def test_uspapermoney_files_are_tracked_and_documented():
    tracked = subprocess.run(["git", "ls-files", str(DATA)], cwd=ROOT,
                             capture_output=True, text=True).stdout
    if not tracked:
        pytest.skip("not a git checkout")
    assert re.search(r"star_notes/printings_1_1995\.csv", tracked)
    assert "star_notes/SOURCES.md" in tracked
    text = " ".join((DATA / "SOURCES.md").read_text().replace(">", " ").split())
    assert "feel free to use, copy, steal" in text


def test_specs_no_longer_exclude_uspapermoney_data():
    for spec in ("DollarDetective.spec", "DollarDetective-cuda.spec", "crop_tool.spec"):
        assert "printings_" not in (ROOT / spec).read_text(), spec


def test_pre_2002_series_resolve_from_chart_data():
    assert {"1993", "1995"} <= set(sn.available_series("1"))
    info = sn.lookup("F00100000*", "1995")
    assert info and info.run is not None
    assert info.run.source == ""          # chart row, not a BEP report


def test_shipped_extra_printings_parse_cleanly():
    rows = [r for r in sn.extra_printings() if r["denomination"] == "1"]
    assert len(rows) >= 7
    assert sn.extra_problems() == []
    assert all(r["note"] for r in rows)   # every hand-added row says where it came from


def test_extra_printing_fills_bep_gap():
    # 2013 B Nov 2014 (3,200,001-9,600,000) is missing from the BEP report.
    info = sn.lookup("B05000000*", "2013")
    assert info and any(r.kind == "missing" for r in info.matches)
