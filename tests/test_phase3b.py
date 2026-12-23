import datetime as dt

import polars as pl

from rcs import phase3b


def test_only_late_events_with_a_value_are_blanked():
    lf = pl.LazyFrame({
        "decision": [dt.date(2019, 3, 10)] * 4,
        "dpdmaxdateyear_596T": [2019.0, 2019.0, 2019.0, None],
        "dpdmaxdatemonth_89T": [4.0, 3.0, 4.0, None],
        "dpdmax_139P": [30.0, 30.0, 0.0, 5.0],
        "overdueamountmax_155A": [7.0, 7.0, 7.0, 7.0],
    })
    out = phase3b.blank_late(lf).collect()
    assert out["dpdmax_139P"].to_list() == [None, 30.0, 0.0, 5.0]  # late, same month, zero, no date
    assert out["dpdmaxdateyear_596T"].to_list() == [None, 2019.0, 2019.0, None]
    assert out["overdueamountmax_155A"].to_list() == [7.0] * 4  # a different event
