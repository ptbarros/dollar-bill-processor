"""Star note run lookup (TEST: Series 1995 $1 only).

Ed's request: when a star note turns up, show its production run the way he
writes it on the label by hand, e.g. ``1.28M/8.96M Sheets Run 1 of 4``:

    1.28M   size of this star run
    8.96M   total star notes printed for that district in the series
    Sheets  replacement usage (Sheets vs Pack)
    Run 1 of 4  which of the district's listed runs this note is from

and flag serials the BEP printed more than once (restart errors), which are
worth more.

Data (patterns/data/star_notes/, built by tools/parse_star_tables.py):
  runs_<denom>.csv               one row per run (mycurrencycollection.com tables)
  printings_<denom>_<series>.csv one row per monthly printing (uspapermoney.io)

The two sources can disagree:
  * 1995 B run 1: the runs table's footnote says it was printed three times,
    the monthly chart shows a fourth printing (Sep 97). "Printed N times" comes
    from the printings, not the footnote.
  * 1995 A-4 and F-3/F-4 are in the monthly chart but missing from the runs
    table. Run counts ("of N") and district totals include those chart-only
    runs (sized from the chart), so a note can't read "Run 5 of 4".
Runs follow the BEP's 3.2M-serial blocks (100,000 sheets x 32): run n covers
serials (n-1)*3.2M+1 .. n*3.2M.

Also: online_lookup_url() builds a mycurrencycollection.com lookup link that
opens with denomination/series/serial already filled in and searched.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import List, Optional
from urllib.parse import quote

from dollar_detective.resource_path import app_base

LOOKUP_BASE = 'https://www.mycurrencycollection.com/reference/star-notes/lookup'

RUN_BLOCK = 3_200_000


def _run_block(number: int) -> int:
    return (number - 1) // RUN_BLOCK + 1


_SERIAL_RE = re.compile(r'^([A-L])(\d{8})\*$')


def data_dir() -> Path:
    return app_base() / 'patterns' / 'data' / 'star_notes'


def is_star(serial: str) -> bool:
    return bool(serial) and serial.strip().endswith('*')


def online_lookup_url(serial: str, series: str = '', denomination: str = '1') -> str:
    """mycurrencycollection.com lookup link.

    With a series it uses the site's pre-filled form path
    ``/lookup/<denomination>/<series>/<serial>``, which runs the search on load.
    Without one we can only open the blank lookup page.
    """
    serial = (serial or '').strip().upper()
    series = (series or '').strip().upper()
    if not series or not serial:
        return LOOKUP_BASE
    return f'{LOOKUP_BASE}/{quote(str(denomination))}/{quote(series)}/{quote(serial, safe="*")}'


@dataclass
class Printing:
    month: str
    facility: str
    start: int
    end: int


@dataclass
class StarRunInfo:
    serial: str
    series: str
    denomination: str
    district: str
    run: Optional[int] = None          # run number as the table labels it (B-1 -> 1)
    run_size: Optional[int] = None
    estimated: bool = False
    usage: str = ''                    # 'SHEET' / 'PACK' / ''
    print_date: str = ''
    note: str = ''
    district_total: int = 0            # star notes printed for the district (all runs)
    district_runs: int = 0             # number of runs for the district
    chart_only_runs: List[int] = field(default_factory=list)  # runs only the monthly chart has
    printings: List[Printing] = field(default_factory=list)

    @property
    def times_printed(self) -> int:
        return len(self.printings)

    def label_text(self) -> str:
        """Ed's label line, e.g. '1.28M/8.96M Sheets Run 1 of 4'."""
        if self.run is None:
            return ''
        parts = [f'{fmt_count(self.run_size)}/{fmt_count(self.district_total)}']
        if self.usage:
            parts.append('Sheets' if self.usage == 'SHEET' else 'Pack')
        parts.append(f'Run {self.run} of {self.district_runs}')
        return ' '.join(parts)

    def summary(self) -> str:
        """One line for the UI: label text + estimate + duplicate flag."""
        bits = []
        label = self.label_text()
        if label:
            bits.append(label + (' (est.)' if self.estimated else ''))
        else:
            bits.append('Not in any listed star run')
        if self.run in self.chart_only_runs:
            bits.append('run size from monthly chart (not in run table)')
        if self.times_printed > 1:
            months = ', '.join(p.month for p in self.printings)
            bits.append(f'printed {self.times_printed}x ({months})')
        return ' · '.join(bits)


def fmt_count(n: Optional[int]) -> str:
    """1280000 -> '1.28M', 8960000 -> '8.96M', 3200000 -> '3.2M', 640000 -> '640K'."""
    if not n:
        return '?'
    if n >= 1_000_000:
        return f'{n / 1_000_000:.2f}'.rstrip('0').rstrip('.') + 'M'
    if n >= 1_000:
        return f'{n / 1_000:.1f}'.rstrip('0').rstrip('.') + 'K'
    return str(n)


@lru_cache(maxsize=None)
def _load_runs(denomination: str) -> tuple:
    path = data_dir() / f'runs_{denomination}.csv'
    if not path.exists():
        return ()
    with open(path, newline='', encoding='utf-8') as fh:
        return tuple(csv.DictReader(fh))


@lru_cache(maxsize=None)
def _load_printings(denomination: str, series: str) -> tuple:
    path = data_dir() / f'printings_{denomination}_{series}.csv'
    if not path.exists():
        return ()
    with open(path, newline='', encoding='utf-8') as fh:
        return tuple(csv.DictReader(fh))


def has_data(series: str, denomination: str = '1') -> bool:
    series = (series or '').strip().upper()
    return any(r['series'] == series for r in _load_runs(str(denomination)))


def lookup(serial: str, series: str, denomination: str = '1') -> Optional[StarRunInfo]:
    """Run info for a star serial like 'B00445778*', or None if the serial isn't
    a $1-format star or we have no data for that series."""
    m = _SERIAL_RE.match((serial or '').strip().upper())
    series = (series or '').strip().upper()
    denomination = str(denomination)
    if not m or not series or not has_data(series, denomination):
        return None
    district, number = m.group(1), int(m.group(2))

    rows = [r for r in _load_runs(denomination)
            if r['series'] == series and r['district'] == district]
    district_printings = [p for p in _load_printings(denomination, series)
                          if p['district'] == district]
    listed = {int(r['run']) for r in rows}
    # Runs the monthly chart shows but the runs table doesn't, sized from the
    # chart's printings (a printing can span several 3.2M run blocks).
    chart_only = {}
    for p in district_printings:
        start, end = int(p['start']), int(p['end'])
        for n in range(_run_block(start), _run_block(end) + 1):
            if n in listed:
                continue
            lo, hi = max(start, (n - 1) * RUN_BLOCK + 1), min(end, n * RUN_BLOCK)
            chart_only[n] = chart_only.get(n, 0) + (hi - lo + 1)
    info = StarRunInfo(serial=serial.strip().upper(), series=series,
                       denomination=denomination, district=district,
                       district_runs=len(listed | set(chart_only)),
                       district_total=sum(int(r['run_size'] or 0) for r in rows)
                       + sum(chart_only.values()),
                       chart_only_runs=sorted(chart_only))
    for r in rows:
        if int(r['start']) <= number <= int(r['end']):
            info.run = int(r['run'])
            info.run_size = int(r['run_size']) if r['run_size'] else None
            info.estimated = r['estimated'] == 'True'
            info.usage = r['usage']
            info.print_date = r['print_date']
            info.note = r['note']
            break
    else:
        n = _run_block(number)
        if n in chart_only:   # only the monthly chart knows this run
            info.run, info.run_size = n, chart_only[n]

    info.printings = [
        Printing(p['month'], p['facility'], int(p['start']), int(p['end']))
        for p in district_printings
        if int(p['start']) <= number <= int(p['end'])
    ]
    return info


if __name__ == '__main__':
    import sys
    for s in (sys.argv[1:] or ['B00445778*']):
        i = lookup(s, '1995')
        print(s, '->', i.summary() if i else 'no data')
        print('   ', online_lookup_url(s, '1995'))
