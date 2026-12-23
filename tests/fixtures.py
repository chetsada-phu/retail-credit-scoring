"""Tiny synthetic tables with the competition's file layout. No real data."""
import re

import polars as pl

DECISION = "2019-03-10"


def write(root, table, shard_frames):
    (root / "train").mkdir(exist_ok=True)
    for old in (root / "train").glob("*.parquet"):
        if re.fullmatch(rf"train_{table}(_\d+)?\.parquet", old.name):
            old.unlink()
    for i, frame in enumerate(shard_frames):
        suffix = f"_{i}" if len(shard_frames) > 1 else ""
        frame.write_parquet(root / "train" / f"train_{table}{suffix}.parquet")


def make_root(root):
    """Cases 1, 2 are train weeks, 3 is validation, 4 is test (week 70)."""
    ids = [1, 2, 3, 4]
    weeks = [0, 55, 69, 70]
    write(root, "base", [pl.DataFrame({
        "case_id": ids,
        "date_decision": [DECISION] * 4,
        "MONTH": [201903, 202001, 202004, 202005],
        "WEEK_NUM": weeks,
        "target": [0, 1, 0, 1],
    })])
    write(root, "static_0", [
        pl.DataFrame({"case_id": [1, 2], "amt_1A": [10.0, None], "lastdate_2D": ["2019-03-01", None],
                      "previouscontdistrict_112M": ["x", "y"]}),
        pl.DataFrame({"case_id": [3, 4], "amt_1A": [30.0, 40.0], "lastdate_2D": ["2019-03-20", "2019-01-01"],
                      "previouscontdistrict_112M": ["x", "y"]}),
    ])
    write(root, "static_cb_0", [pl.DataFrame({
        "case_id": [1, 2], "pmtssum_45A": [1.0, 2.0], "birthdate_574D": ["1980-01-01"] * 2})])
    write(root, "applprev_1", [
        pl.DataFrame({"case_id": [1, 1, 1], "num_group1": [0, 1, 2], "credamount_1A": [5.0, 7.0, None],
                      "status_1L": ["b", "a", None], "familystate_726L": ["m"] * 3}),
        pl.DataFrame({"case_id": [4], "num_group1": [0], "credamount_1A": [9.0],
                      "status_1L": ["z"], "familystate_726L": ["s"]}),
    ])
    write(root, "credit_bureau_a_1", [pl.DataFrame({
        "case_id": [1, 1], "num_group1": [0, 1], "dpdmaxdateyear_596T": [2017.0, 2019.0],
        "dpdmaxdatemonth_89T": [1.0, 2.0], "isactive_1L": [True, False]})])
    write(root, "person_1", [pl.DataFrame({
        "case_id": [1, 1, 2], "num_group1": [0, 1, 0],
        "mainoccupationinc_384A": [1000.0, 9999.0, 2000.0], "sex_738L": ["F", "M", "M"]})])
    write(root, "person_2", [pl.DataFrame({"case_id": [1], "num_group1": [0], "num_group2": [0],
                                           "addres_zip_823M": ["x"]})])
    write(root, "applprev_2", [pl.DataFrame({
        "case_id": [1, 1, 1], "num_group1": [0, 0, 1], "num_group2": [0, 1, 0],
        "cacccardblochreas_147M": ["a", "b", None], "conts_type_509L": ["spouse"] * 3,
        "credacc_cards_status_52L": ["on", "on", "off"]})])
    write(root, "credit_bureau_a_2", [pl.DataFrame({
        "case_id": [1, 1, 1], "num_group1": [0, 0, 1], "num_group2": [0, 1, 0],
        "pmts_dpd_1073P": [0.0, 30.0, None], "pmts_dpd_303P": [None, None, 5.0],
        "pmts_overdue_1140A": [1.0, 2.0, 3.0], "pmts_overdue_1152A": [None, None, None],
        "pmts_year_1139T": [2018.0, 2019.0, 2019.0], "pmts_month_158T": [12.0, 4.0, 2.0],
        "pmts_year_507T": [2019.0] * 3, "pmts_month_706T": [5.0] * 3,
        "subjectroles_name_541M": ["r"] * 3},
        schema_overrides={"pmts_overdue_1152A": pl.Float64})])
    write(root, "credit_bureau_b_2", [pl.DataFrame({
        "case_id": [1, 1], "num_group1": [0, 1], "num_group2": [0, 0],
        "pmts_dpdvalue_108P": [0.0, 10.0], "pmts_pmtsoverdue_635A": [0.0, 4.0],
        "pmts_date_1107D": ["2019-03-09", "2019-03-12"]})])
    for table in ["other_1", "tax_registry_a_1", "tax_registry_b_1", "tax_registry_c_1",
                  "credit_bureau_b_1", "deposit_1", "debitcard_1"]:
        amount = {"tax_registry_a_1": "amount_4527230A", "tax_registry_b_1": "amount_4917619A",
                  "tax_registry_c_1": "pmtamount_36A"}.get(table, "amt_1A")
        write(root, table, [pl.DataFrame({"case_id": [1], "num_group1": [0], amount: [1.0]})])
    return root
