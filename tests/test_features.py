import json

import polars as pl
import pytest
from fixtures import make_root

from rcs import features, phase1


@pytest.fixture
def built(tmp_path):
    root = make_root(tmp_path)
    table, stats = features.build(root, rules=False)
    return table.sort("case_id"), stats


def row(table, case_id):
    return table.filter(pl.col("case_id") == case_id).to_dicts()[0]


def test_one_row_per_case_and_test_weeks_never_loaded(built):
    table, _ = built
    assert table["case_id"].to_list() == [1, 2, 3]
    assert table["WEEK_NUM"].max() == 69


def test_sensitive_columns_and_their_derivatives_are_absent(built):
    table, _ = built
    for name in ["sex_738L", "birthdate_574D", "familystate_726L", "previouscontdistrict_112M",
                 "addres_zip_823M", "conts_type_509L", "subjectroles_name_541M"]:
        assert not [c for c in table.columns if name in c], name


def test_dates_become_days_from_decision(built):
    table, stats = built
    assert row(table, 1)["static_0__lastdate_2D"] == -9
    assert row(table, 3)["static_0__lastdate_2D"] == 10
    assert stats["after_decision"]["static_0__lastdate_2D"] == {"non_null": 1, "after": 0, "lag_median": None, "lag_p90": None}


def test_years_become_years_before_decision_and_months_are_dropped(built):
    table, _ = built
    r = row(table, 1)
    assert (r["credit_bureau_a_1__dpdmaxdateyear_596T__min"], r["credit_bureau_a_1__dpdmaxdateyear_596T__max"]) == (0, 2)
    assert not [c for c in table.columns if "month_89T" in c]
    assert r["credit_bureau_a_1__isactive_1L__mean"] == 0.5


def test_depth1_aggregates(built):
    r = row(built[0], 1)
    assert r["applprev_1__count"] == 3
    assert r["applprev_1__credamount_1A__max"] == 7
    assert r["applprev_1__credamount_1A__sum"] == 12
    assert r["applprev_1__status_1L__nunique"] == 2
    assert r["applprev_1__status_1L__mode"] == "a"  # tie broken alphabetically
    assert row(built[0], 2)["applprev_1__count"] is None


def test_person_values_come_from_the_applicant_only(built):
    r = row(built[0], 1)
    assert r["person_1__mainoccupationinc_384A"] == 1000
    assert r["person_1__count"] == 2


def test_bureau_payments_aggregate_by_contract_then_case(built):
    r = row(built[0], 1)
    assert r["credit_bureau_a_2__count"] == 2
    assert r["credit_bureau_a_2__pmts_dpd_1073P__max__max"] == 30
    assert r["credit_bureau_a_2__months_late__sum"] == 2
    assert r["credit_bureau_a_2__pmts_overdue_1140A__max__mean"] == 2.5
    assert r["credit_bureau_a_2__pmts_overdue_1152A__max__sum"] is None  # all missing is not zero


def test_other_depth2_tables(built):
    r = row(built[0], 1)
    assert r["applprev_2__records__sum"] == 3
    assert r["applprev_2__cacccardblochreas_147M__nunique__max"] == 2
    assert r["credit_bureau_b_2__late__sum"] == 1
    assert r["credit_bureau_b_2__pmts_date_1107D__days_max__max"] == 2


def test_payments_dated_after_the_decision_are_counted(built):
    stats = built[1]["after_decision"]
    assert stats["credit_bureau_a_2__pmts_year_month"] == {
        "non_null": 6, "after": 4, "lag_median": 2.0, "lag_p90": 2.0}
    assert stats["credit_bureau_b_2__pmts_date_1107D"] == {
        "non_null": 2, "after": 1, "lag_median": 2.0, "lag_p90": 2.0}


def test_report_is_aggregate_only_and_stops_at_week_69(tmp_path):
    root = make_root(tmp_path)
    out = tmp_path / "report.json"
    phase1.run(root, out, min_cell=1)
    report = json.loads(out.read_text())
    assert report["rows"] == 3
    assert [w["WEEK_NUM"] for w in report["by_week"]] == [0, 55, 69]
    assert report["by_month"][1] == {"MONTH": 202001, "cases": 1, "default_rate": 1.0}
    assert report["missing_by_window"]["static_0__amt_1A"] == {"train": 0.5, "validation": 0.0}
    assert report["coverage_by_month"][0]["static_cb_0"] == 1.0
    assert "case_id" not in out.read_text()


def test_report_refuses_cells_below_the_minimum(tmp_path):
    with pytest.raises(ValueError, match="fewer than 20"):
        phase1.run(make_root(tmp_path), tmp_path / "report.json")


def test_leakage_screen_uses_train_labels_only(tmp_path):
    root = make_root(tmp_path)
    out = tmp_path / "report.json"
    phase1.run(root, out, min_cell=1)
    report = json.loads(out.read_text())
    assert report["train_auc"]["person_1__mainoccupationinc_384A"] == 1.0
    assert "static_0__amt_1A" not in report["train_auc"]  # only one class has a value
    late = report["default_rate_by_late_date"]["credit_bureau_b_2__pmts_date_1107D__days_max__max"]
    assert late == {"after": {"cases": 1, "default_rate": 0.0, "rate_from_month_mix": 0.0},
                    "not_after": {"cases": 0, "default_rate": None, "rate_from_month_mix": None}}


def test_empty_calendar_rows_are_not_counted_as_payments(built):
    stats = built[1]["after_decision"]
    active, closed = (stats[f"credit_bureau_a_2__{k}_payments"] for k in ("active", "closed"))
    assert (active["non_null"], active["after"]) == (3, 1)
    assert (closed["non_null"], closed["after"]) == (1, 1)  # two rows carry a date but no payment


def test_unparseable_dates_are_counted(tmp_path):
    root = make_root(tmp_path)
    path = root / "train" / "train_static_0_0.parquet"
    pl.read_parquet(path).with_columns(lastdate_2D=pl.Series(["bad", None])).write_parquet(path)
    assert features.build(root, rules=False)[1]["unparsed_dates"] == {"static_0__lastdate_2D": 1}
