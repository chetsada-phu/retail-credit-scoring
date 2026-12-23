"""Post-decision rules approved after Phase 1. Decision date in fixtures is 2019-03-10."""
import polars as pl
import pytest
from fixtures import make_root, write

from rcs import features

EARLY, LATE = "2019-03-01", "2019-03-20"


@pytest.fixture
def table(tmp_path):
    root = make_root(tmp_path)
    write(root, "applprev_1", [pl.DataFrame({
        "case_id": [1, 1], "num_group1": [0, 1], "creationdate_885D": [EARLY, LATE],
        "approvaldate_319D": [LATE, EARLY], "credamount_1A": [5.0, 7.0]})])
    write(root, "applprev_2", [pl.DataFrame({
        "case_id": [1, 1], "num_group1": [0, 1], "num_group2": [0, 0],
        "cacccardblochreas_147M": ["a", "b"], "credacc_cards_status_52L": ["on", "on"]})])
    # row 0: both sides fine; row 1: active late, closed fine; row 2: only a late side
    write(root, "credit_bureau_a_1", [pl.DataFrame({
        "case_id": [1, 1, 1], "num_group1": [0, 1, 2],
        "dateofcredstart_739D": [EARLY, LATE, LATE], "dateofcredstart_181D": [EARLY, EARLY, None],
        "dpdmax_139P": [1.0, 50.0, 60.0], "dpdmax_757P": [2.0, 3.0, None],
        "lastupdate_1112D": [EARLY] * 3})])
    write(root, "credit_bureau_a_2", [pl.DataFrame({
        "case_id": [1], "num_group1": [0], "num_group2": [0],
        "pmts_dpd_1073P": [90.0], "pmts_dpd_303P": [4.0],
        "pmts_overdue_1140A": [9.0], "pmts_overdue_1152A": [1.0],
        "pmts_year_1139T": [2019.0], "pmts_month_158T": [4.0],
        "pmts_year_507T": [2019.0], "pmts_month_706T": [3.0]})])
    write(root, "static_0", [pl.DataFrame({
        "case_id": [1, 2], "lastdelinqdate_224D": [LATE, EARLY], "firstdatedue_489D": [LATE, EARLY]})])
    for name, amount, ids in [("tax_registry_a_1", "amount_4527230A", [1]),
                              ("tax_registry_b_1", "amount_4917619A", [1, 2]),
                              ("tax_registry_c_1", "pmtamount_36A", [3])]:
        write(root, name, [pl.DataFrame({"case_id": ids, "num_group1": [0] * len(ids),
                                         amount: [float(10 * len(ids))] * len(ids)})])
    out = features.build(root, rules=True)[0].sort("case_id")
    return out


def test_records_created_after_the_decision_are_dropped(table):
    r = table.row(0, named=True)
    assert (r["applprev_1__count"], r["applprev_1__credamount_1A__sum"]) == (1, 5)
    assert r["applprev_2__records__sum"] == 1  # the dropped application's rows go too


def test_late_event_dates_are_blanked_but_scheduled_dates_stay(table):
    r = table.row(0, named=True)
    assert r["static_0__lastdelinqdate_224D"] is None
    assert r["static_0__firstdatedue_489D"] == 10
    assert r["applprev_1__approvaldate_319D__max"] is None


def test_only_the_late_side_of_a_bureau_row_is_removed(table):
    r = table.row(0, named=True)
    assert r["credit_bureau_a_1__count"] == 2
    assert r["credit_bureau_a_1__dpdmax_139P__max"] == 1
    assert r["credit_bureau_a_1__dpdmax_757P__max"] == 3
    assert r["credit_bureau_a_2__pmts_dpd_1073P__max__max"] is None
    assert r["credit_bureau_a_2__pmts_dpd_303P__max__max"] == 4


def test_timestamps_are_not_predictors(table):
    assert not [c for c in table.columns if "lastupdate" in c or "responsedate" in c]


def test_tax_sources_merge_with_one_provider_per_case(table):
    assert table["tax_registry__amount__sum"].to_list() == [10, 40 / 2, 10]
    assert table["tax_registry__count"].to_list() == [1, 1, 1]
    assert not [c for c in table.columns if c.startswith(("tax_registry_a", "tax_registry_b", "tax_registry_c"))]
