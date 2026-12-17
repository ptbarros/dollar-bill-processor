#!/usr/bin/env python3
"""Parse a saved uspapermoney.io series chart into a star-printings CSV.

Output (one row per monthly star printing) feeds dollar_detective/star_notes.py:
    curl -sL -o usp.html https://www.uspapermoney.io/serials/f1995_s.html
    python -I tools/parse_star_tables.py usp.html --series 1995 \
        > patterns/data/star_notes/printings_1_1995.csv
(Chart URLs: f<year>_s.html, or f<year><letter>s.html for e.g. 2017A.)

The chart is a transcription of the BEP's monthly production reports. The site
invites reuse ("feel free to use, copy, steal, &c. anything you'd like"; see
patterns/data/star_notes/SOURCES.md), so the generated files are committed and
shipped. The app prefers the BEP PDFs themselves (they also say Sheets vs
Regular, which the chart doesn't) and uses chart rows only before Oct 2002.
We deliberately do NOT scrape mycurrencycollection.com (no permission, per Ed
2026-11-27).
"""

import argparse
import csv
import re
import sys

PRINTING_FIELDS = ['denomination', 'series', 'district', 'month', 'facility',
                   'start', 'end', 'quantity', 'gapped']

RUN_BLOCK = 3_200_000      # one star run = 100,000 sheets x 32 notes
NOTES_PER_SHEET = 32

_MONTH_TH = re.compile(r'<th[^>]*>\s*([A-Z][a-z]{2})&nbsp;(\d{2})\s*</th>')
# A gap-free star cell, e.g. <td class="dc">B&nbsp;000&nbsp;00001&nbsp;*<br>B&nbsp;006&nbsp;40000&nbsp;*</td>.
# Pages vary: class "fwC"/"report dc", <span class="q"> or <a name> inside --
# so match any td whose class has a dc/fw token, strip inner tags, then read
# the two star serials from its text.
_TD = re.compile(r'<td[^>]*class="([^"]*)"[^>]*>((?:(?!<td).)*?)</td>', re.S)  # innermost td only
_FACILITY = re.compile(r'\b(dc|fw)[A-Za-z]*\b')
_STAR_RANGE = re.compile(r'([A-L]) (\d{3}) (\d{5}) \* ?[A-L] (\d{3}) (\d{5}) \*')


def _star_cells(page: str):
    for td in _TD.finditer(page):
        fac = _FACILITY.search(td.group(1))
        if not fac:
            continue
        text = re.sub(r'<[^>]+>', ' ', td.group(2)).replace('&nbsp;', ' ')
        text = re.sub(r'\s+', ' ', text)
        for m in _STAR_RANGE.finditer(text):
            yield td.start(), fac.group(1), m


# A gapped (pre-Sep-1995) run: "B#1[80000]" = run 1 of district B, 80,000
# sheets, serials spread with gaps through that run's 3.2M block. No bracket
# ("K#1") = the full 100,000-sheet standard.
_GAPPED = re.compile(r'(?:<span class="(dc|fw)[A-Za-z]*">|>|\s)\s*([A-L])#(\d+)(?:\[(\d+)\])?\s*(?=<)')


def parse_printings(page: str, denomination: str, series: str):
    """Walk the chart in document order; each star cell belongs to the most
    recent month header. Notes after the "Series statistics" section (prose)
    are ignored."""
    stop = page.find('Series statistics')
    if stop > 0:
        page = page[:stop]
    tokens = sorted(
        [(m.start(), 'month', m) for m in _MONTH_TH.finditer(page)] +
        [(pos, 'star', (fac, m)) for pos, fac, m in _star_cells(page)] +
        [(m.start(), 'gapped', m) for m in _GAPPED.finditer(page)],
        key=lambda t: t[0])
    month = ''
    for _, kind, m in tokens:
        if kind == 'month':
            month = f'{m.group(1)} {m.group(2)}'
            continue
        row = {'denomination': denomination, 'series': series, 'month': month}
        if kind == 'star':
            fac, m = m
            start, end = int(m.group(2) + m.group(3)), int(m.group(4) + m.group(5))
            row.update(district=m.group(1), start=start, end=end,
                       facility='FW' if fac == 'fw' else 'DC',
                       quantity=end - start + 1, gapped=False)
        else:
            n = int(m.group(3))
            sheets = int(m.group(4)) if m.group(4) else 100_000
            row.update(district=m.group(2),
                       facility={'fw': 'FW', 'dc': 'DC'}.get(m.group(1) or '', ''),
                       start=(n - 1) * RUN_BLOCK + 1, end=n * RUN_BLOCK,
                       quantity=sheets * NOTES_PER_SHEET, gapped=True)
        yield row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('html')
    ap.add_argument('--series', required=True, help="the chart's series, e.g. 1995 or 2017A")
    ap.add_argument('--denomination', default='1')
    args = ap.parse_args(argv)
    with open(args.html, encoding='utf-8') as fh:
        page = fh.read()
    out = csv.DictWriter(sys.stdout, fieldnames=PRINTING_FIELDS, lineterminator='\n')
    out.writeheader()
    n = 0
    for row in parse_printings(page, args.denomination, args.series.upper()):
        out.writerow(row)
        n += 1
    print(f'{n} printings', file=sys.stderr)


if __name__ == '__main__':
    main()
