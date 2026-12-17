"""The updater only downloads (and later runs) files from this repo's GitHub releases."""
from unittest import mock

from dollar_detective import updater

GOOD = "https://github.com/ptbarros/dollar-bill-processor/releases/download/v1.20.0/DollarDetective-1.20.0-setup.exe"


def test_allows_this_repos_release_files():
    assert updater.is_allowed_download(GOOD)


def test_refuses_anything_else():
    for url in [
        "https://evil.example/DollarDetective-setup.exe",
        "http://github.com/ptbarros/dollar-bill-processor/releases/download/v1/x.exe",
        "https://github.com/someoneelse/dollar-bill-processor/releases/download/v1/x.exe",
        "https://github.com/ptbarros/dollar-bill-processor-fork/releases/download/v1/x.exe",
        "https://github.com/ptbarros/dollar-bill-processor/releases/download/../../../evil/x.exe",
        "https://github.com.evil.example/ptbarros/dollar-bill-processor/releases/download/v1/x.exe",
        "", None,
    ]:
        assert not updater.is_allowed_download(url), url


def test_download_asset_never_opens_a_refused_url():
    with mock.patch.object(updater.urllib.request, "urlopen") as op:
        assert updater.download_asset("https://evil.example/x.exe") is None
        op.assert_not_called()
