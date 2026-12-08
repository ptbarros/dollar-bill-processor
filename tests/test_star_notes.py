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
    # Never read the developer's real extra-printings file.
    monkeypatch.setattr(sn, 'user_extra_file', lambda: tmp_path / 'no-user-extra.csv')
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


# ---- BEP report data: merge with local chart data, two-letter serials --------

BEP_HEADER = ('denomination,series,district,prefix,month,facility,start,end,'
              'quantity,gapped,usage,source\n')


def _bep(tmp_path, denom, series, rows):
    (tmp_path / f'bep_printings_{denom}_{series}.csv').write_text(
        BEP_HEADER + ''.join(f'{denom},{series},{r}\n' for r in rows))
    sn._load_printings.cache_clear()


def test_bep_rows_win_and_local_rows_only_fill_pre_2002(tmp_path):
    # Local chart: a 1999 Mar 00 printing (before the BEP reports) and an
    # Oct 02 one the BEP report also has.
    (tmp_path / 'printings_1_1999.csv').write_text(
        HEADER + '1,1999,L,Mar 00,DC,1,3200000,3200000,False,\n'
                 '1,1999,L,Oct 02,FW,12800001,19200000,6400000,False,\n')
    _bep(tmp_path, '1', '1999', [
        'L,,Oct 02,FW,12800001,19200000,6400000,False,PACK,bosrfrnp-oct02.pdf'])
    runs = sn.district_runs('1999', 'L')
    assert [(r.month, r.source) for r in runs] == [
        ('Mar 00', ''), ('Oct 02', 'bosrfrnp-oct02.pdf'), ('Oct 02', 'bosrfrnp-oct02.pdf')]
    assert sum(r.quantity for r in runs) == 9_600_000      # Oct 02 not double counted


def test_two_letter_serials_match_on_series_letter(tmp_path):
    _bep(tmp_path, '20', '2017', [
        'E,N,Feb 19,DC,1,6400000,6400000,False,PACK,feb-fy19.pdf',
        'E,M,Feb 19,DC,1,320000,320000,False,SHEET,feb-fy19.pdf'])
    info = sn.lookup('NE01234567*', '2017', '20')
    assert info and info.label_text() == '3.2M/6.4M Regular Run 1 of 2'
    assert sn.lookup('E01234567*', '2017', '20') is None    # needs the series letter
    assert sn.districts('2017', '20') == [('M', 'E'), ('N', 'E')]


def test_one_letter_serials_ignore_the_bep_series_letter(tmp_path):
    # 2020+ reports list a series letter even for $1; $1 serials don't carry one.
    _bep(tmp_path, '1', '2021', ['D,Q,Jan 23,FW,1,500000,500000,False,SHEET,x.pdf'])
    info = sn.lookup('D00012345*', '2021', '1')
    assert info and info.label_text() == '500K/500K Sheets Run 1 of 1'
    assert sn.lookup('QD00012345*', '2021', '1') is None


# ---- hand-added extra printings ------------------------------------------------

EXTRA_HEADER = ('denomination,series,district,prefix,month,facility,start,end,'
                'quantity,usage,kind,note\n')


@pytest.fixture
def user_extra(tmp_path, monkeypatch):
    path = tmp_path / 'user' / 'extra_star_printings.csv'
    monkeypatch.setattr(sn, 'user_extra_file', lambda: path)
    return path


def test_extra_printings_fill_a_gap_and_mark_est(tmp_path, user_extra):
    _bep(tmp_path, '1', '2017A', [
        'A,,Jan 20,DC,1,3200000,3200000,False,PACK,jan-fy20.pdf'])
    assert sn.lookup('A06138160*', '2017A').run is None      # BEP knows only run 1
    sn.ensure_user_extra_file()
    with open(user_extra, 'a', encoding='utf-8') as fh:       # as Ed would type it
        fh.write('1,2017a,a,,,,"3,200,001","6,400,000",,Regular,missing,seen by Ed\n'
                 '1,2017A,A,,,,6400001,9600000,3200000,Regular,est,collector reports\n')
    sn.reload_data()
    info = sn.lookup('A06138160*', '2017A')
    assert info.label_text() == '3.2M/9.6M Regular Run 2 of 3'
    assert info.run.kind == 'missing' and info.run.note == 'seen by Ed'
    assert sn.lookup('A08368036*', '2017A').label_text() == '3.2M est/9.6M Regular Run 3 of 3'


def test_shipped_and_user_extra_files_merge_without_duplicates(tmp_path, user_extra):
    row = '1,2013,B,,Oct 14,DC,1,250000,250000,Sheets,missing,report omits it\n'
    (tmp_path / 'extra_printings.csv').write_text(EXTRA_HEADER + row)
    user_extra.parent.mkdir(parents=True)
    user_extra.write_text(EXTRA_HEADER + row + '1,2013,B,,,,oops,,,,missing,\n')
    sn.reload_data()
    runs = sn.district_runs('2013', 'B')
    assert sum(1 for r in runs if r.kind) == 1
    assert sn.extra_problems() == ['extra_star_printings.csv line 3']
    assert '2013' in sn.available_series('1')


def test_ensure_user_extra_file_writes_only_a_header(user_extra):
    path = sn.ensure_user_extra_file()
    assert path.read_text().strip() == ','.join(sn.EXTRA_FIELDS)
