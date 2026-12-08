"""tools/parse_bep_reports.py on text snippets of each report layout (no PDFs)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import parse_bep_reports as p  # noqa: E402


def rows(text):
    return [(r["denom"], r["code"], r["prefix"], r["district"], r["start"], r["end"], r["qty"])
            for r in p.parse_rows(text)]


def test_2002_plain_layout():
    page = """
                      EASTERN CURRENCY FACILITY
                    FISCAL YEAR 2003      FISCAL MONTH OCTOBER
 STAR      NOTES                          SERIAL NUMBERS              QUANTITY OF
DENOM      SERIES              FROM                           TO   SHEETS      NOTES
  $50.00    2001      CB           1 *         CB     320,000 *     10,000
   $1.00    1999          L   12,800,001 *      L   19,200,000 *                 6,400,000
"""
    assert rows(page) == [("50", "2001", "C", "B", 1, 320000, 10000),
                          ("1", "1999", "", "L", 12800001, 19200000, 6400000)]
    assert p.page_facility(page) == "DC"
    assert p.page_period(page, None) == (2002, 10)           # FY2003 October = Oct 2002


def test_2014_filler_and_wrapped_quantity():
    page = """
                    WESTERN CURRENCY FACILITY
                    FISCAL YEAR 2014 FISCAL MONTH DECEMBER
             $1.00                      2013S              K     3,200,001*       K     12,800,000 *
                                                                                                   Table c ell intentionally left
                                                                                                   blank                            9,600,000
"""
    assert rows(page) == [("1", "2013S", "", "K", 3200001, 12800000, 9600000)]
    assert p.page_period(page, None) == (2013, 12)


def test_blank_cell_typos_and_quantity_between_serials():
    page = """
$1.00    2017S          B                1 * Blank Cell      B      3,200,000 *        Blank Cell    B3,200,000
$20.00   2017G         NJ                1 * Blank Cell     NJ        320,000 *          10,000ll     Blank Cell
  $1.00   2017S      H                 1*                                                 Blank Cell        3,200,000
                                                                      H     3,200,000*
    $1.00 2013S         L             9.600,001*                   L   12,800,000*         Blank Cell            3,200,000
"""
    assert rows(page) == [
        ("1", "2017S", "", "B", 1, 3200000, 3200000),
        ("20", "2017G", "N", "J", 1, 320000, 10000),
        ("1", "2017S", "", "H", 1, 3200000, 3200000),
        ("1", "2013S", "", "L", 9600001, 12800000, 3200000),
    ]


def test_series_code_on_the_line_above():
    page = """
            2013S                                                                    4,000              CELL IS BLANK
$2.00                  L                1*          L           128,000*
"""
    assert rows(page) == [("2", "2013S", "", "L", 1, 128000, 4000)]


def test_2025_layout_with_scan_glitches_and_mixed_letter_forms():
    page = """
                                                Washington DC Facility
                                                  Calendar Year: 2025
                                                Calendar Month: August
Star Notes Printed
              $2      N/A      2021S     Q      J          3,200,001 *         Q     J          6,400,000 •                            3,200,000
              $2      N/A      2021S     Q      J                    1•        Q     J            500,000 *                10,000
              $1     2017S          E                    1*               E         3,200,000 *                         3,200,000
"""
    assert rows(page) == [("2", "2021S", "Q", "J", 3200001, 6400000, 3200000),
                          ("2", "2021S", "Q", "J", 1, 500000, 10000),
                          ("1", "2017S", "", "E", 1, 3200000, 3200000)]
    assert p.page_facility(page) == "DC"
    assert p.page_period(page, None) == (2025, 8)


def test_series_names_and_usage():
    assert [p.series_name(c) for c in ("2017SA", "2017GA", "2006N", "2013G", "2001")] == \
        ["2017A", "2017A", "2006", "2013", "2001"]
    base = dict(start=1, end=320000)
    assert p.classify(dict(base, qty=320000))[0] == "PACK"
    assert p.classify(dict(base, qty=10000))[0] == "SHEET"      # 10,000 sheets x 32
    assert p.classify(dict(base, qty=6400))[0] == "SHEET"       # x 50 (newer sheets)
    assert p.classify(dict(base, qty=7))[2]                     # flagged, not guessed
