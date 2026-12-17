"""Star note run lookup.

Ed's request: when a star note turns up, show its production run the way he
writes it on the label by hand, e.g. ``3.2M/22.65M Regular Run 4 of 8``:

    3.2M      notes in this run
    22.65M    star notes printed for that district in the series (all runs,
              duplicate printings included)
    Regular   usage: "Sheets" or "Regular" (blank when the source doesn't say)
    Run 4 of 8  this run's place among the district's runs

and flag serials the BEP printed more than once (restart errors), which are
worth more.

Model (matches Ed's hand lookups, e.g. 1993 B, 2013 B, 2017A L): a star *run*
is one printing's slice of a 3.2M-serial block (100,000 sheets x 32 notes;
run n covers serials (n-1)*3.2M+1 .. n*3.2M). A printing of 6.4M therefore
counts as two runs, and when the BEP printed the same serials twice (e.g.
2013 B: DC Nov 2014 and Fort Worth Jun 2016) each printing is its own run.
Runs are numbered by block, then by print date.

Data, one row per monthly star printing:

* patterns/data/star_notes/bep_printings_<denom>_<series>.csv -- parsed from
  the BEP's own monthly production reports (FY2003 on; public-domain US
  government data, committed and shipped). Built by tools/fetch_bep_reports.py
  + tools/parse_bep_reports.py. Gives facility (DC/FW) and usage (SHEET/PACK)
  for every printing.
* patterns/data/star_notes/printings_<denom>_<series>.csv -- uspapermoney.io's
  star-note charts via tools/parse_star_tables.py (committed and shipped; the
  site invites reuse, see SOURCES.md there). Used only for printings before
  Oct 2002, which the BEP reports don't cover (series 1993/1995, early 1999).
* extra printings, added BY HAND: printings the BEP reports leave out (some
  months' reports simply omit them, e.g. 2013 B Oct/Nov 2014) and "est" runs
  known only from notes collectors have found. One shipped file,
  patterns/data/star_notes/extra_printings.csv, plus the user's own working
  copy in the user-data folder (extra_star_printings.csv) so edits survive
  updates. Columns: denomination,series,district,prefix,month,facility,start,
  end,quantity,usage,kind,note -- kind is "missing" or "est"; note says where
  the figure came from. They're always shown as added by hand, never mixed up
  with government figures.

We do NOT use mycurrencycollection.com's data (no permission, per Ed
2026-11-27). Their "est" run sizes are their own research and aren't in the
BEP reports, so those runs can't be reproduced. online_lookup_url() only
LINKS to their lookup, pre-filled.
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

# $1/$2: "B12345678*"; $5-$100 (1996+): series letter + district, "MB12345678*".
_SERIAL_RE = re.compile(r'^([A-Z])?([A-L])(\d{8})\*$')
BEP_START = (2002, 10)   # first month the BEP reports cover (FY2003)
_MONTHS = {m: i for i, m in enumerate(
    'Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split(), 1)}


def _run_block(number: int) -> int:
    return (number - 1) // RUN_BLOCK + 1


def _month_key(month: str) -> tuple:
    """'Sep 97' -> (1997, 9); unknown -> (9999, 99)."""
    try:
        name, yy = month.split()
        yy = int(yy)
        return (1900 + yy if yy >= 50 else 2000 + yy, _MONTHS[name])
    except (ValueError, KeyError):
        return (9999, 99)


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
class Run:
    number: int        # place among the district's runs (1-based)
    block: int         # 3.2M serial block
    lo: int
    hi: int
    quantity: int      # notes printed in this run
    month: str
    facility: str      # 'DC' / 'FW' / ''
    usage: str         # 'SHEET' / 'PACK' / ''
    gapped: bool       # pre-Sep-1995: serials spread with gaps through the block
    source: str = ''   # BEP report file name, or '' for the uspapermoney chart data
    kind: str = ''     # '' = from a data file; 'missing' / 'est' = added by hand
    note: str = ''     # where a hand-added figure came from

    def covers(self, number: int) -> bool:
        return self.lo <= number <= self.hi


@dataclass
class StarRunInfo:
    serial: str
    series: str
    denomination: str
    district: str
    runs: List[Run] = field(default_factory=list)      # all of the district's runs
    matches: List[Run] = field(default_factory=list)   # runs containing this serial
    facility: str = ''                                 # facility we chose by, if any

    @property
    def run(self) -> Optional[Run]:
        """The run this note is from: the one matching its facility when the
        serial was printed more than once, else the earliest."""
        if not self.matches:
            return None
        if self.facility:
            for r in self.matches:
                if r.facility == self.facility:
                    return r
        return self.matches[0]

    @property
    def times_printed(self) -> int:
        return len(self.matches)

    @property
    def district_total(self) -> int:
        return sum(r.quantity for r in self.runs)

    def label_text(self) -> str:
        """Ed's label line, e.g. '3.2M/22.65M Regular Run 4 of 8'."""
        run = self.run
        if run is None:
            return ''
        # Ed's sheet puts "est" right after the run size: "3.2M est/9.6M".
        size = fmt_count(run.quantity) + (' est' if run.kind == 'est' else '')
        parts = [f'{size}/{fmt_count(self.district_total)}']
        if run.usage:
            # Ed's words: SHEET runs -> "Sheets", PACK runs -> "Regular".
            parts.append('Sheets' if run.usage == 'SHEET' else 'Regular')
        parts.append(f'Run {run.number} of {len(self.runs)}')
        return ' '.join(parts)

    def summary(self) -> str:
        """One line for the UI: label text + duplicate flag."""
        label = self.label_text()
        bits = [label or 'Not in any listed star run']
        if self.times_printed > 1:
            printings = ', '.join(
                f'{r.month}{" " + r.facility if r.facility else ""}' for r in self.matches)
            bits.append(f'DUPLICATE: printed {self.times_printed}x ({printings})')
            if not self.facility and len({r.facility for r in self.matches}) > 1:
                bits.append('check DC/FW on the note to pick the run')
        return ' · '.join(bits)


def fmt_count(n: Optional[int]) -> str:
    """Ed's style: 1280000 -> '1.28M', 4025000 -> '4.025M', 3200000 -> '3.2M',
    640000 -> '640K'."""
    if not n:
        return '?'
    if n >= 1_000_000:
        return f'{n / 1_000_000:.3f}'.rstrip('0').rstrip('.') + 'M'
    if n >= 1_000:
        return f'{n / 1_000:.1f}'.rstrip('0').rstrip('.') + 'K'
    return str(n)


EXTRA_FIELDS = ['denomination', 'series', 'district', 'prefix', 'month', 'facility',
                'start', 'end', 'quantity', 'usage', 'kind', 'note']
EXTRA_KINDS = ('missing', 'est')


def _read(path: Path) -> list:
    if not path.exists():
        return []
    # utf-8-sig: a CSV saved from Excel starts with a byte-order mark.
    with open(path, newline='', encoding='utf-8-sig') as fh:
        return list(csv.DictReader(fh))


def user_extra_file() -> Path:
    """The user's own extra-printings file (survives app updates)."""
    from dollar_detective.resource_path import user_data_dir
    return user_data_dir() / 'extra_star_printings.csv'


def ensure_user_extra_file() -> Path:
    """Create the user's extra-printings file with just its header row."""
    path = user_extra_file()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', newline='', encoding='utf-8') as fh:
            csv.writer(fh).writerow(EXTRA_FIELDS)
    return path


def _clean_int(v) -> int:
    return int(str(v).replace(',', '').strip())


def extra_printings() -> list:
    """Hand-added printings (shipped file + the user's), normalised; rows that
    don't parse are skipped and listed by extra_problems()."""
    rows, problems, seen = [], [], set()
    for path in (data_dir() / 'extra_printings.csv', user_extra_file()):
        for i, r in enumerate(_read(path), 2):
            try:
                rec = {k: (r.get(k) or '').strip() for k in EXTRA_FIELDS}
                rec['series'] = rec['series'].upper()
                rec['district'] = rec['district'].upper()
                rec['prefix'] = rec['prefix'].upper()
                rec['facility'] = rec['facility'].upper()
                rec['usage'] = {'SHEETS': 'SHEET', 'REGULAR': 'PACK'}.get(
                    rec['usage'].upper(), rec['usage'].upper())
                rec['kind'] = rec['kind'].lower() or 'missing'
                start, end = _clean_int(rec['start']), _clean_int(rec['end'])
                qty = _clean_int(rec['quantity']) if rec['quantity'] else end - start + 1
                if not (rec['denomination'] and rec['series'] and rec['district']) \
                        or end < start or rec['kind'] not in EXTRA_KINDS:
                    raise ValueError
            except (ValueError, TypeError):
                problems.append(f'{path.name} line {i}')
                continue
            rec.update(start=str(start), end=str(end), quantity=str(qty), gapped='False',
                       source='')
            key = (rec['denomination'], rec['series'], rec['prefix'], rec['district'],
                   rec['start'], rec['end'], rec['month'])
            if key not in seen:
                seen.add(key)
                rows.append(rec)
    extra_printings.problems = problems
    return rows


extra_printings.problems = []


def extra_problems() -> list:
    return list(extra_printings.problems)


def reload_data():
    """Forget cached printings (after the extra-printings file is edited)."""
    _load_printings.cache_clear()


@lru_cache(maxsize=256)
def _load_printings(denomination: str, series: str) -> tuple:
    """BEP-report printings, plus local pre-Oct-2002 rows the reports don't
    cover (or every local row when there's no BEP file for the series)."""
    bep = _read(data_dir() / f'bep_printings_{denomination}_{series}.csv')
    local = _read(data_dir() / f'printings_{denomination}_{series}.csv')
    if bep:
        local = [r for r in local if _month_key(r.get('month', '')) < BEP_START]
    extra = [r for r in extra_printings()
             if r['denomination'] == denomination and r['series'] == series]
    return tuple(bep + local + extra)


def has_data(series: str, denomination: str = '1') -> bool:
    return bool(_load_printings(str(denomination), (series or '').strip().upper()))


def available_series(denomination: str = '1') -> List[str]:
    """Series with any printing data for a denomination, oldest first."""
    names = set()
    for pat in (f'bep_printings_{denomination}_*.csv', f'printings_{denomination}_*.csv'):
        for p in data_dir().glob(pat):
            names.add(p.stem.rsplit('_', 1)[-1])
    names |= {r['series'] for r in extra_printings() if r['denomination'] == str(denomination)}
    return sorted(names, key=lambda n: (n[:4], n[4:]))


def districts(series: str, denomination: str = '1') -> List[tuple]:
    """(prefix, district) pairs with printings; prefix is '' for $1/$2."""
    out = set()
    for p in _load_printings(str(denomination), series):
        out.add(('' if str(denomination) in ('1', '2') else p.get('prefix', ''),
                 p['district']))
    return sorted(out)


def district_runs(series: str, district: str, denomination: str = '1',
                  prefix: str = '') -> List[Run]:
    """Split each printing into per-block runs and number them. `prefix` is the
    series letter of a two-letter ($5-$100) serial; $1/$2 serials have none
    (the BEP's newer reports list one anyway, so it's ignored there)."""
    raw = []
    one_letter = str(denomination) in ('1', '2')
    for p in _load_printings(str(denomination), series):
        if p['district'] != district:
            continue
        if not one_letter and prefix and p.get('prefix', '') != prefix:
            continue
        start, end = int(p['start']), int(p['end'])
        gapped = p.get('gapped') == 'True'
        common = dict(month=p['month'], facility=p.get('facility', ''),
                      usage=(p.get('usage') or '').upper(), gapped=gapped,
                      source=p.get('source', ''), kind=p.get('kind', ''),
                      note=p.get('note', ''))
        if gapped:
            raw.append(dict(block=_run_block(start), lo=start, hi=end,
                            quantity=int(p['quantity']), **common))
            continue
        for n in range(_run_block(start), _run_block(end) + 1):
            lo, hi = max(start, (n - 1) * RUN_BLOCK + 1), min(end, n * RUN_BLOCK)
            raw.append(dict(block=n, lo=lo, hi=hi, quantity=hi - lo + 1, **common))
    raw.sort(key=lambda r: (r['block'], _month_key(r['month']), r['lo']))
    return [Run(number=i, **r) for i, r in enumerate(raw, 1)]


def lookup(serial: str, series: str, denomination: str = '1',
           facility: str = '') -> Optional[StarRunInfo]:
    """Run info for a star serial like 'B03607674*', or None if the serial isn't
    a $1-format star or we have no data for that series. `facility` ('DC'/'FW',
    e.g. from the front plate's FW mark) picks the run when the serial was
    printed more than once."""
    m = _SERIAL_RE.match((serial or '').strip().upper())
    series = (series or '').strip().upper()
    denomination = str(denomination)
    if not m or not series or not has_data(series, denomination):
        return None
    prefix, district, number = m.group(1) or '', m.group(2), int(m.group(3))
    one_letter = denomination in ('1', '2')
    if one_letter and prefix:
        return None                    # $1/$2 serials have a single letter
    if not one_letter and not prefix:
        return None
    runs = district_runs(series, district, denomination, prefix)
    return StarRunInfo(serial=serial.strip().upper(), series=series,
                       denomination=denomination, district=district, runs=runs,
                       matches=[r for r in runs if r.covers(number)],
                       facility=(facility or '').upper())


def facility_from_plate(front_plate: str) -> str:
    """'FW' when the front plate reads as a Fort Worth plate, else ''.

    Only the positive case is trusted: a plate read without the FW mark may
    just be an OCR miss, so we don't infer 'DC' (lookup then falls back to
    the earliest printing, which is the original DC run in the known cases).
    """
    return 'FW' if (front_plate or '').strip().upper().startswith('FW') else ''


if __name__ == '__main__':
    import sys
    args = sys.argv[1:] or ['1995', 'B00445778*']
    series, serials = args[0], args[1:]
    for s in serials:
        i = lookup(s, series)
        print(s, '->', i.summary() if i else 'no data')
