#!/usr/bin/env python3
"""Parse saved star-note pages into the CSVs used by dollar_detective/star_notes.py.

TEST TOOL (Series 1995 proof of concept for Ed's star-note request). Both
sources are third-party compilations of BEP data, so don't ship the generated
CSVs in a release until Paul has decided on permission (or we've rebuilt them
from BEP reports -- note bep.gov only has monthly PDFs back to ~FY2008, so
pre-2008 series like 1995 can't come from BEP's site).

Two sources, two outputs:

  runs       mycurrencycollection.com $N star-note tables -> one row per RUN
             (run number, serial range, run size, Sheet/Pack usage, print date)
      curl -sL -o mcc.html \
        https://www.mycurrencycollection.com/reference/star-notes/1-dollar-star-note-tables
      python -I tools/parse_star_tables.py runs mcc.html --series 1995 \
        > patterns/data/star_notes/runs_1.csv

  printings  uspapermoney.io series chart -> one row per monthly star PRINTING
             (month, facility, start, end). Used to spot serials printed more
             than once (BEP restart errors), which the runs table can miss.
      curl -sL -o usp.html https://www.uspapermoney.io/serials/f1995_s.html
      python -I tools/parse_star_tables.py printings usp.html --series 1995 \
        > patterns/data/star_notes/printings_1_1995.csv

Each table row on the page is:
    run number (e.g. "B-1") | start serial | end serial | run size [est]
    [help-tip note] | "Usage: SHEET|PACK|n/a" | print date MM/YYYY
grouped under "Series NNNN" headings.
"""

import argparse
import csv
import html as htmlmod
import re
import sys

FIELDS = ['denomination', 'series', 'district', 'run', 'start', 'end',
          'run_size', 'estimated', 'usage', 'print_date', 'note']

_ROW = re.compile(r'<tr[^>]*>(.*?)</tr>', re.S)
_HEADING = re.compile(r'<h[1-4][^>]*>\s*Series\s+([0-9]{4}[A-Z]?)\s*</h[1-4]>', re.S)


def _text(fragment: str) -> str:
    fragment = re.sub(r'<[^>]+>', ' ', fragment)
    return re.sub(r'\s+', ' ', htmlmod.unescape(fragment)).strip()


def _serial_digits(text: str) -> int:
    digits = re.sub(r'\D', '', text)
    return int(digits) if digits else 0


def parse(page: str, denomination: str):
    # Split the page at each "Series NNNN" heading so every row knows its series.
    heads = list(_HEADING.finditer(page))
    for idx, head in enumerate(heads):
        series = head.group(1)
        end = heads[idx + 1].start() if idx + 1 < len(heads) else len(page)
        for row in _ROW.finditer(page[head.end():end]):
            cells = re.findall(r'<td[^>]*class="([^"]*)"[^>]*>(.*?)</td>', row.group(1), re.S)
            if not cells:
                continue
            by_class = {}
            for cls, body in cells:
                by_class.setdefault(cls.split('__')[-1], []).append(body)
            run_cell = by_class.get('run-number-column', [''])[0]
            range_cell = by_class.get('range-column', [''])[0]
            size_cell = by_class.get('run-size-column', [''])[0]
            type_cells = by_class.get('run-type-column', ['', ''])
            run = _text(run_cell)
            m = re.match(r'([A-L])-(\d+)$', run)
            if not m:
                continue
            start = re.search(r'start-number">(.*?)</div>', range_cell, re.S)
            stop = re.search(r'end-number">(.*?)</div>', range_cell, re.S)
            note = re.search(r'help-tip content="([^"]*)"', size_cell)
            size_text = _text(re.sub(r'<help-tip.*', '', size_cell, flags=re.S))
            size = re.search(r'[\d,]+', size_text)
            usage = _text(type_cells[0]).replace('Usage:', '').strip().upper()
            yield {
                'denomination': denomination,
                'series': series,
                'district': m.group(1),
                'run': int(m.group(2)),
                'start': _serial_digits(_text(start.group(1))) if start else '',
                'end': _serial_digits(_text(stop.group(1))) if stop else '',
                'run_size': int(size.group(0).replace(',', '')) if size else '',
                'estimated': 'est' in size_text.lower(),
                'usage': usage if usage in ('SHEET', 'PACK') else '',
                'print_date': _text(type_cells[1]) if len(type_cells) > 1 else '',
                'note': htmlmod.unescape(note.group(1)) if note else '',
            }


PRINTING_FIELDS = ['denomination', 'series', 'district', 'month', 'facility',
                   'start', 'end']

_MONTH_TH = re.compile(r'<th[^>]*>\s*([A-Z][a-z]{2})&nbsp;(\d{2})\s*</th>')
# A gap-free star cell: "<td class="dc">B&nbsp;000&nbsp;00001&nbsp;*<br>B&nbsp;006&nbsp;40000&nbsp;*</td>"
_STAR_CELL = re.compile(
    r'<td[^>]*class="(dc|fw)"[^>]*>\s*([A-L])&nbsp;(\d{3})&nbsp;(\d{5})&nbsp;\*'
    r'\s*<br>\s*[A-L]&nbsp;(\d{3})&nbsp;(\d{5})&nbsp;\*\s*</td>')


def parse_printings(page: str, denomination: str, series: str):
    """Walk the chart in document order; each star cell belongs to the most
    recent month header. (Pre-Sep-1995 runs were printed with gaps and appear
    as "A#1[80000]"; those aren't serial ranges and are skipped.)"""
    tokens = sorted(
        [(m.start(), 'month', m) for m in _MONTH_TH.finditer(page)] +
        [(m.start(), 'star', m) for m in _STAR_CELL.finditer(page)],
        key=lambda t: t[0])
    month = ''
    for _, kind, m in tokens:
        if kind == 'month':
            month = f'{m.group(1)} {m.group(2)}'
            continue
        yield {
            'denomination': denomination, 'series': series,
            'district': m.group(2), 'month': month,
            'facility': 'FW' if m.group(1) == 'fw' else 'DC',
            'start': int(m.group(3) + m.group(4)),
            'end': int(m.group(5) + m.group(6)),
        }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('kind', choices=['runs', 'printings'])
    ap.add_argument('html')
    ap.add_argument('--denomination', default='1')
    ap.add_argument('--series', action='append',
                    help='runs: only these series (repeatable; default all). '
                         'printings: the chart\'s series (required).')
    args = ap.parse_args(argv)
    with open(args.html, encoding='utf-8') as fh:
        page = fh.read()
    if args.kind == 'runs':
        fields, rows = FIELDS, (r for r in parse(page, args.denomination)
                                if not args.series or r['series'] in args.series)
    else:
        if not args.series or len(args.series) != 1:
            ap.error('printings needs exactly one --series (the chart\'s series)')
        fields, rows = PRINTING_FIELDS, parse_printings(page, args.denomination,
                                                        args.series[0])
    out = csv.DictWriter(sys.stdout, fieldnames=fields, lineterminator='\n')
    out.writeheader()
    n = 0
    for row in rows:
        out.writerow(row)
        n += 1
    print(f'{n} {args.kind}', file=sys.stderr)


if __name__ == '__main__':
    main()
