#!/usr/bin/env python3
"""Download the BEP's monthly production reports (public-domain US government
data) into a local cache, for tools/parse_bep_reports.py.

The index page lists every report from FY2003 on:
  https://www.bep.gov/currency/production-figures/monthly-production-reports

Already-downloaded files are skipped, so re-running only fetches new months.

    python tools/fetch_bep_reports.py              # -> ~/.cache/dd-bep-reports
    python tools/fetch_bep_reports.py --cache DIR
"""
import argparse
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

INDEX = "https://www.bep.gov/currency/production-figures/monthly-production-reports"
BASE = "https://www.bep.gov"
DEFAULT_CACHE = Path.home() / ".cache" / "dd-bep-reports"
UA = "DollarDetective-maintainer-tool/1.0"


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def report_links(html: str) -> list:
    """Unique /system/files/...pdf links, in page order."""
    seen, out = set(), []
    for m in re.finditer(r'href="?(/system/files/[^"\s>]+?\.pdf)', html, re.I):
        link = m.group(1)
        if link not in seen:
            seen.add(link)
            out.append(link)
    return out


def local_name(link: str) -> str:
    return urllib.parse.unquote(link.rsplit("/", 1)[-1]).replace(" ", "_")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--delay", type=float, default=0.5, help="seconds between downloads")
    args = ap.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)

    html = _get(INDEX).decode("utf-8", errors="replace")
    (args.cache / "index.html").write_text(html, encoding="utf-8")
    links = report_links(html)
    new = 0
    for link in links:
        dest = args.cache / local_name(link)
        if dest.exists() and dest.stat().st_size > 0:
            continue
        try:
            data = _get(BASE + link)
        except Exception as e:
            print(f"FAILED {link}: {e}", file=sys.stderr)
            continue
        if not data.startswith(b"%PDF"):
            print(f"not a PDF, skipped: {link}", file=sys.stderr)
            continue
        dest.write_bytes(data)
        new += 1
        time.sleep(args.delay)
    print(f"{len(links)} reports listed, {new} downloaded -> {args.cache}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
