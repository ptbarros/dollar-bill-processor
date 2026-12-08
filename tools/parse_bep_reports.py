#!/usr/bin/env python3
"""Parse the star-note tables out of the BEP monthly production reports
(downloaded by tools/fetch_bep_reports.py) into the printings CSVs that
dollar_detective/star_notes.py reads.

Public-domain US government data, so the output is committed and shipped:
  patterns/data/star_notes/bep_printings_<denom>_<series>.csv
  columns: denomination,series,district,prefix,month,facility,start,end,
           quantity,gapped,usage,source

Each report page covers one facility (Eastern/Washington DC = DC,
Western/Fort Worth = FW) and one month. Its star table lists denomination,
series code, serial range and a quantity in either the SHEETS or the NOTES
column. A SHEETS row counts sheets, so usage and note count come from the
serial range: quantity == range -> PACK (Ed's "Regular"); quantity x 32 or
x 50 == range -> SHEET ("Sheets").

Four layouts are handled (2002-09 plain; ~2010-19 with "Table cell
intentionally left blank" filler and wrapped quantities; 2020+ with
separate series-letter / bank-letter columns and scan-like glitches such as
'•' for '*' and '51 ,200,000'). Pages whose text can't be extracted (a font
with no character map: Feb/Mar 2026 so far) are reported, not guessed.

    python tools/parse_bep_reports.py                    # all denominations
    python tools/parse_bep_reports.py --cache DIR --out DIR --report anomalies.txt
"""
import argparse
import collections
import csv
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_CACHE = Path.home() / ".cache" / "dd-bep-reports"
DEFAULT_OUT = REPO / "patterns" / "data" / "star_notes"
FIELDS = ["denomination", "series", "district", "prefix", "month", "facility",
          "start", "end", "quantity", "gapped", "usage", "source"]

MONTHS = ["JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE", "JULY",
          "AUGUST", "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER"]

_NUM = r"\d[\d,]*"
# Only star rows end their serials in '*' (regular rows end in a suffix letter),
# so rows are found by their serial range wherever they sit on the page.
# 2020+ layout: separate series-letter and bank-letter columns: "Q J 1* Q J 500,000*"
PAIR_NEW = re.compile(
    rf"\b([A-Z])\s+([A-Z])\s+({_NUM})\s*\*\s+\1\s+\2\s+({_NUM})\s*\*")
# Older layouts: "K 3,200,001* K 12,800,000 *", "CB 1 * CB 320,000 *"
# (A wrapped row can put its quantity between the two: "H 1*  3,200,000 \n H 3,200,000*".)
PAIR_OLD = re.compile(
    rf"\b([A-Z]{{1,2}})\s+({_NUM})\s*\*\s+(?:({_NUM})\s+)?\1\s+({_NUM})\s*\*")
DENOM = re.compile(r"\$\s?(\d+)(?:\.00)?\b")
SERIES = re.compile(r"\b((?:19|20)\d\d[A-Z]{0,3})\b")
NUMS = re.compile(rf"(?<![\d.,])({_NUM})(?=[lI]{{0,2}}(?![\w.,]))")   # tolerates '1,920,000l', 'B3,200,000'
BACK = 400   # chars to look back for a row's denomination / series


def series_name(code: str) -> str:
    """BEP series code -> printed series: '2017SA'/'2017GA' -> '2017A',
    '2006N'/'2013G'/'2021S' -> '2006'/'2013'/'2021', '2001' -> '2001'."""
    m = re.match(r"((?:19|20)\d\d)([SNG]?)(A?)$", code)
    if not m:
        return code
    return m.group(1) + m.group(3)


def clean(text: str) -> str:
    text = text.replace("•", "*").replace("★", "*")
    # Accessibility filler in empty cells, in its many spellings: "Table cell
    # intentionally left blank", "Blank Cell", "CELL IS BLANK", "null", ...
    text = re.sub(r"(?i)\b(table\s+)?c\s?ell(\s+is)?(\s+intentionally)?(\s+left)?(\s+blank)?\b",
                  " ", text)
    text = re.sub(r"(?i)\b(intentionally|left|blank|null)\b", " ", text)
    text = re.sub(r"(\d) ,(\d)", r"\1,\2", text)          # '51 ,200,000'
    text = re.sub(r"(\d)\.(\d{3})(?=[,*\s]|$)", r"\1,\2", text)  # '6,400.001', '9.600,001'
    return text


def page_period(page: str, fallback):
    """(year, month_index 1-12) of the report, or fallback."""
    m = re.search(r"FISCAL\s+YEAR:?\s*(\d{4}).{0,80}?FISCAL\s+MONTH:?\s*([A-Z]+)", page,
                  re.I | re.S)
    if m:
        fy, mon = int(m.group(1)), m.group(2).upper()
        if mon in MONTHS:
            mi = MONTHS.index(mon) + 1
            return (fy - 1 if mi >= 10 else fy, mi)   # FY starts in October
    y = re.search(r"Calendar\s+Year:?\s*(\d{4})", page, re.I)
    mo = re.search(r"Calendar\s+Month:?\s*([A-Za-z]+)", page, re.I)
    if y and mo and mo.group(1).upper() in MONTHS:
        return (int(y.group(1)), MONTHS.index(mo.group(1).upper()) + 1)
    return fallback


def page_facility(page: str) -> str:
    head = page[:1500].upper()
    if "WESTERN" in head or "FORT WORTH" in head:
        return "FW"
    if "EASTERN" in head or "WASHINGTON DC" in head:
        return "DC"
    return ""


def _int(s: str) -> int:
    return int(s.replace(",", ""))


def parse_rows(page: str):
    """Yield a dict for every star row on a report page."""
    text = clean(page)
    anchors = []
    for m in PAIR_NEW.finditer(text):
        anchors.append((m.start(), m.end(), dict(
            prefix=m.group(1), district=m.group(2),
            start=_int(m.group(3)), end=_int(m.group(4)))))
    # Both forms can share a page (2019+: "$20 ... N E 1* N E ..." beside
    # "$1 ... E 1* E ..." -- $1 notes have no series letter).
    new_spans = [(s, e) for s, e, _ in anchors]
    for m in PAIR_OLD.finditer(text):
        if any(s <= m.start() < e or m.start() <= s < m.end() for s, e in new_spans):
            continue
        letters = m.group(1)
        anchors.append((m.start(), m.end(), dict(
            prefix=letters[0] if len(letters) == 2 else "", district=letters[-1],
            start=_int(m.group(2)), end=_int(m.group(4)),
            mid_qty=_int(m.group(3)) if m.group(3) else None)))
    anchors.sort(key=lambda a: a[0])
    taken_end = 0          # text before this offset already gave up its numbers
    for i, (s, e, row) in enumerate(anchors):
        back_from = max(taken_end, s - BACK, anchors[i - 1][1] if i else 0)
        back = text[back_from:s]
        denoms, series = DENOM.findall(back), SERIES.findall(back)
        if not denoms or not series:
            continue                     # not a table row (e.g. a stray match)
        row["denom"], row["code"] = denoms[-1], series[-1]
        nxt = anchors[i + 1][0] if i + 1 < len(anchors) else len(text)
        after = text[e:nxt]
        # The next row's denomination starts on its own line; stop there.
        cut = DENOM.search(after)
        line_end = after.rfind("\n", 0, cut.start()) if cut else -1
        own = after[:line_end] if cut and line_end > 0 else after
        nums = [(m.start(), _int(m.group(1))) for m in NUMS.finditer(own)]
        nums = [(o, n) for o, n in nums if n > 0]
        mid = row.pop("mid_qty", None)
        if nums:
            row["qty"] = nums[0][1]
            taken_end = e + nums[0][0] + 1
        elif mid:
            row["qty"] = mid          # wrapped row: quantity sat between the serials
            taken_end = e
        else:
            # Quantity printed on the line ABOVE the row (seen 2015-16): the last
            # number before the denomination that isn't part of the series code.
            dpos = back.rfind("$")
            pre = [int(n.replace(",", "")) for n in NUMS.findall(back[:dpos] if dpos > 0 else "")
                   if not SERIES.fullmatch(n) and "," in n]
            row["qty"] = pre[-1] if pre else None
            taken_end = e
        yield row


def classify(row):
    """(usage, notes, problem) from the quantity vs the serial range."""
    span = row["end"] - row["start"] + 1
    q = row["qty"]
    if q is None:
        return "", span, "no quantity found"
    if q == span:
        return "PACK", span, ""
    if q * 32 == span or q * 50 == span:
        return "SHEET", span, ""
    return "", span, f"quantity {q:,} doesn't fit range {span:,}"


def pdf_pages(pdf: Path) -> list:
    out = subprocess.run(["pdftotext", "-layout", str(pdf), "-"],
                         capture_output=True, text=True, errors="replace")
    return out.stdout.split("\f")


def readable(text: str) -> bool:
    return bool(re.search(r"FEDERAL\s+RESERVE\s+NOTES", text, re.I))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--report", type=Path, help="write anomalies here too")
    args = ap.parse_args()

    pdfs = sorted(args.cache.glob("*.pdf"))
    if not pdfs:
        print(f"No reports in {args.cache}; run tools/fetch_bep_reports.py first.")
        return 1
    rows, problems, unreadable = [], [], []
    seen = set()
    for pdf in pdfs:
        pages = pdf_pages(pdf)
        if not readable("".join(pages)):
            unreadable.append(pdf.name)
            continue
        period, fac = None, ""
        for page in pages:
            period = page_period(page, period)
            fac = page_facility(page) or fac      # continuation pages have no header
            for r in parse_rows(page):
                usage, notes, problem = classify(r)
                if period is None:
                    problem = (problem + "; " if problem else "") + "no report month"
                month = (f"{MONTHS[period[1] - 1][:3].title()} {period[0] % 100:02d}"
                         if period else "")
                rec = dict(denomination=r["denom"], series=series_name(r["code"]),
                           district=r["district"], prefix=r["prefix"], month=month,
                           facility=fac, start=r["start"], end=r["end"],
                           quantity=notes, gapped="False", usage=usage, source=pdf.name)
                if problem:
                    problems.append(f"{pdf.name}: ${r['denom']} {r['code']} "
                                    f"{r['prefix']}{r['district']} {r['start']:,}-{r['end']:,}: {problem}")
                key = (rec["denomination"], rec["series"], rec["prefix"], rec["district"],
                       rec["start"], rec["end"], rec["month"], rec["facility"])
                if key in seen:          # same row repeated in a report
                    continue
                seen.add(key)
                rows.append(rec)

    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["denomination"], r["series"])].append(r)
    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("bep_printings_*.csv"):
        old.unlink()
    for (denom, series), recs in sorted(groups.items()):
        recs.sort(key=lambda r: (r["prefix"], r["district"], r["start"], r["month"]))
        with open(args.out / f"bep_printings_{denom}_{series}.csv", "w",
                  newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(recs)

    summary = [f"{len(pdfs)} reports, {len(unreadable)} unreadable, "
               f"{len(rows)} star printings -> {len(groups)} files in {args.out}"]
    if unreadable:
        summary.append("Unreadable (no text layer / broken font): " + ", ".join(unreadable))
    summary.append(f"{len(problems)} rows need a look:")
    summary += ["  " + p for p in problems]
    print("\n".join(summary[:3] + summary[3:40]))
    if args.report:
        args.report.write_text("\n".join(summary) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
