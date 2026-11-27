"""Star note run lookup.

Uses a small synthetic printings CSV (tmp_path) shaped like Ed's real cases,
so the tests don't depend on the gitignored patterns/data/star_notes files.
"""

import pytest

from dollar_detective import star_notes as sn

HEADER = 'denomination,series,district,month,facility,start,end,quantity,gapped,usage\n'
ROWS = {
    # 2013 B shape: DC prints, then Fort Worth re-prints the same serials.
    '2013': [
        'B,Oct 14,DC,1,250000,250000,False,SHEET',
        'B,Nov 14,DC,3200001,9600000,6400000,False,PACK',
        'B,Jun 16,FW,1,6400000,6400000,False,',
        'B,Jul 16,FW,6400001,9600000,3200000,False,',
        'B,Apr 17,FW,9600001,16000000,6400000,False,',
    ],
    # 1993 B shape: pre-Sep-1995 gapped runs, sized in sheets x 32.
    '1993': [
        'B,Aug 94,DC,1,3200000,2560000,True,',
        'B,Mar 95,DC,3200001,6400000,640000,True,',
        'B,Apr 95,DC,6400001,9600000,2560000,True,',
    ],
}


@pytest.fixture(autouse=True)
def fixture_data(tmp_path, monkeypatch):
    for series, rows in ROWS.items():
        (tmp_path / f'printings_1_{series}.csv').write_text(
            HEADER + ''.join(f'1,{series},{r}\n' for r in rows))
    monkeypatch.setattr(sn, 'data_dir', lambda: tmp_path)
    sn._load_printings.cache_clear()
    yield
    sn._load_printings.cache_clear()


def test_runs_split_by_block_and_numbered_by_date():
    # Ed: 3.2M/22.65M, 8 runs; B00309566 (above DC's 250K) is the FW run 2.
    info = sn.lookup('B00309566*', '2013')
    assert info.label_text() == '3.2M/22.65M Run 2 of 8'
    assert info.times_printed == 1


def test_duplicate_print_picks_run_by_facility():
    # Ed: B09128835 DC = Run 5, B08830325 FW = Run 6, B03607674 FW = Run 4.
    assert sn.lookup('B09128835*', '2013', facility='DC').run.number == 5
    assert sn.lookup('B08830325*', '2013', facility='FW').run.number == 6
    fw = sn.lookup('B03607674*', '2013', facility='FW')
    assert fw.label_text() == '3.2M/22.65M Run 4 of 8'
    assert fw.times_printed == 2 and 'DUPLICATE' in fw.summary()


def test_duplicate_without_facility_defaults_to_earliest_and_says_so():
    info = sn.lookup('B03607674*', '2013')
    assert info.run.month == 'Nov 14'
    assert 'check DC/FW' in info.summary()


def test_usage_words():
    assert sn.lookup('B00100000*', '2013', facility='DC').label_text() == \
        '250K/22.65M Sheets Run 1 of 8'
    assert 'Regular' in sn.lookup('B05000000*', '2013', facility='DC').label_text()


def test_gapped_runs():
    # Ed: B07127042* 1993 -> 2.56M/5.76M Run 3 of 3.
    assert sn.lookup('B07127042*', '1993').label_text() == '2.56M/5.76M Run 3 of 3'


def test_no_data_cases():
    assert sn.lookup('B20000000*', '2013').run is None    # beyond any run
    assert sn.lookup('A12345678B', '2013') is None        # not a star
    assert sn.lookup('B00445778*', '') is None            # series unknown
    assert sn.lookup('B00445778*', '1885') is None        # no data


def test_fmt_count_matches_eds_style():
    assert [sn.fmt_count(n) for n in (1_280_000, 4_025_000, 8_992_000, 3_200_000,
                                      640_000, 250_000)] == \
        ['1.28M', '4.025M', '8.992M', '3.2M', '640K', '250K']


def test_facility_from_plate_only_trusts_fw():
    assert sn.facility_from_plate('FW B 123') == 'FW'
    assert sn.facility_from_plate('B 123') == ''
    assert sn.facility_from_plate('') == ''


def test_online_lookup_url():
    assert sn.online_lookup_url('B00445778*', '1995') == \
        'https://www.mycurrencycollection.com/reference/star-notes/lookup/1/1995/B00445778*'
    assert sn.online_lookup_url('B00445778*', '2017a').endswith('/1/2017A/B00445778*')
    assert sn.online_lookup_url('B00445778*', '') == sn.LOOKUP_BASE
