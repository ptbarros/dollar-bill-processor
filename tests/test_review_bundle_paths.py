"""Opening a review bundle can't write outside its extract folder."""
import zipfile

import pytest

from dollar_detective.review_bundle import read_review_bundle


def _zip(path, names):
    with zipfile.ZipFile(path, "w") as z:
        for n in names:
            z.writestr(n, "x")


@pytest.mark.parametrize("bad", ["../escape.txt", "a/../../escape.txt"])
def test_refuses_paths_that_climb_out(tmp_path, bad):
    zp = tmp_path / "b.zip"
    _zip(zp, ["review_log.csv", bad])
    out = tmp_path / "inbox" / "1"
    with pytest.raises(ValueError):
        read_review_bundle(zp, out)
    assert not (tmp_path / "escape.txt").exists()
    assert not (tmp_path / "inbox" / "escape.txt").exists()


def test_normal_bundle_still_opens(tmp_path):
    zp = tmp_path / "b.zip"
    _zip(zp, ["review_log.csv", "images/front.jpg"])
    res = read_review_bundle(zp, tmp_path / "inbox" / "1")
    assert (tmp_path / "inbox" / "1" / "images" / "front.jpg").exists()
    assert "items" in res
