"""Star note run lookup (Series 1995 $1 test data)."""

from dollar_detective import star_notes as sn


def test_eds_example_matches_his_label():
    # Ed's worked example: he writes "1.28M/8.96M Sheets Run 1 of 4" and says
    # the serial appears in the Sep 95 and Sep 97 production reports.
    info = sn.lookup('B00445778*', '1995')
    assert info.label_text() == '1.28M/8.96M Sheets Run 1 of 4'
    assert info.estimated
    assert [p.month for p in info.printings] == ['Sep 95', 'Sep 97']


def test_low_b_serial_printed_four_times():
    info = sn.lookup('B00200000*', '1995')
    assert info.times_printed == 4


def test_chart_only_run_counts_toward_total():
    # A-4 (Oct 96) is in the monthly chart but not the run table.
    a5 = sn.lookup('A13000000*', '1995')
    assert a5.label_text() == '2.56M/12.16M Pack Run 5 of 5'
    a4 = sn.lookup('A10000000*', '1995')
    assert a4.run == 4 and a4.run_size == 1_280_000
    assert 'monthly chart' in a4.summary()


def test_one_printing_spanning_two_runs():
    assert sn.lookup('J05000000*', '1995').label_text() == '3.2M/6.4M Pack Run 2 of 2'


def test_gap_and_no_data_cases():
    assert sn.lookup('B07000000*', '1995').run is None   # between runs
    assert sn.lookup('A12345678B', '1995') is None       # not a star
    assert sn.lookup('B00445778*', '') is None           # series unknown
    assert sn.lookup('B00445778*', '2017') is None       # no data yet


def test_fmt_count():
    assert [sn.fmt_count(n) for n in (1_280_000, 8_960_000, 3_200_000, 640_000, 160_000)] \
        == ['1.28M', '8.96M', '3.2M', '640K', '160K']


def test_online_lookup_url():
    assert sn.online_lookup_url('B00445778*', '1995') == \
        'https://www.mycurrencycollection.com/reference/star-notes/lookup/1/1995/B00445778*'
    assert sn.online_lookup_url('B00445778*', '2017a').endswith('/1/2017A/B00445778*')
    assert sn.online_lookup_url('B00445778*', '') == sn.LOOKUP_BASE
