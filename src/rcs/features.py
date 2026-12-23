"""One row per case_id. Rules are in docs/plan.md, sections 3 to 6."""
import re
from pathlib import Path

import polars as pl

LAST_TRAIN_WEEK, LAST_VAL_WEEK = 55, 69
MAX_MODE_LEVELS = 50
DEPTH0 = ["static_0", "static_cb_0"]
DEPTH1 = ["applprev_1", "other_1", "tax_registry_a_1", "tax_registry_b_1", "tax_registry_c_1",
          "credit_bureau_a_1", "credit_bureau_b_1", "deposit_1", "debitcard_1"]
PERSON_ALLOW = ["mainoccupationinc_384A", "empl_industry_691L", "safeguarantyflag_411L",
                "contaddr_matchlist_1032L", "contaddr_smempladdr_334L"]
DEPTH2 = ["applprev_2", "credit_bureau_a_2", "credit_bureau_b_2"]  # person_2 is excluded entirely
EXCLUDED = {
    "static_0": ["previouscontdistrict_112M", "equalitydataagreement_891L", "equalityempfrom_62L"],
    "static_cb_0": ["birthdate_574D", "dateofbirth_337D", "dateofbirth_342D", "education_1103M",
                    "education_88M", "maritalst_385M", "maritalst_893M"],
    "applprev_1": ["childnum_21L", "familystate_726L", "employedfrom_700D", "education_1138M",
                   "district_544M"],
    "tax_registry_a_1": ["name_4527232M"],
    "tax_registry_b_1": ["name_4917606M"],
    "tax_registry_c_1": ["employername_160M"],
    "applprev_2": ["conts_type_509L"],
    "credit_bureau_a_2": ["subjectroles_name_541M", "subjectroles_name_838M"],
}
KEYS = ["case_id", "num_group1", "num_group2"]
CONTEXT = ["decision", "WEEK_NUM"]
YEAR = re.compile(r"year_\d+T$")
MONTH = re.compile(r"month_\d+T$")


def shard_paths(root, table):
    name = re.compile(rf"train_{table}(_\d+)?\.parquet")
    paths = sorted(p for p in (Path(root) / "train").glob("*.parquet") if name.fullmatch(p.name))
    if not paths:
        raise FileNotFoundError(f"no shards for {table}")
    return paths


def load_base(root):
    """Weeks above LAST_VAL_WEEK are the test window and are not loaded before Phase 4."""
    return (pl.scan_parquet(shard_paths(root, "base")[0])
            .filter(pl.col("WEEK_NUM") <= LAST_VAL_WEEK)
            .with_columns(pl.col("date_decision").str.to_date("%Y-%m-%d"))
            .collect())


def scan(path, table, base):
    """One shard, restricted to loaded cases and allowed columns, with the decision date attached."""
    lf = pl.scan_parquet(path)
    columns = lf.collect_schema().names()
    if table == "person_1":
        columns = [c for c in columns if c in KEYS or c in PERSON_ALLOW]
    columns = [c for c in columns if c not in EXCLUDED.get(table, [])]
    context = base.lazy().select("case_id", pl.col("date_decision").alias("decision"), "WEEK_NUM")
    return lf.select(columns).join(context, on="case_id", how="inner")


def transform(lf):
    """Dates to days from decision, years to years before it, months dropped, 32-bit floats."""
    out = []
    for name, dtype in lf.collect_schema().items():
        col = pl.col(name)
        if name in KEYS or name in CONTEXT:
            out.append(col)
        elif MONTH.search(name):
            continue
        elif name.endswith("D") and dtype == pl.String:
            days = col.str.to_date("%Y-%m-%d", strict=False) - pl.col("decision")
            out.append(days.dt.total_days().cast(pl.Int32).alias(name))
        elif YEAR.search(name):
            out.append((pl.col("decision").dt.year() - col).cast(pl.Float32).alias(name))
        elif dtype.is_float():
            out.append(col.cast(pl.Float32))
        else:
            out.append(col)
    return lf.select(out)


def count_after(stats, key, frame, value):
    """Add up, for train weeks, how many values exist and how many postdate the decision."""
    values = frame.filter(pl.col("WEEK_NUM") <= LAST_TRAIN_WEEK).select(
        value.alias("v")).collect()["v"].drop_nulls()
    seen = stats.setdefault(key, {"non_null": 0, "lags": []})
    seen["non_null"] += values.len()
    seen["lags"].append(values.filter(values > 0).cast(pl.Float32))


def summarise_after(stats):
    out = {}
    for key, seen in stats.items():
        lags = pl.concat(seen["lags"])
        out[key] = {"non_null": seen["non_null"], "after": lags.len(),
                    "lag_median": lags.median(), "lag_p90": lags.quantile(0.9)}
    return out


def low_cardinality(paths, table, base):
    train = base.filter(pl.col("WEEK_NUM") <= LAST_TRAIN_WEEK)
    lf = pl.concat([scan(p, table, train) for p in paths])
    strings = [c for c, t in lf.collect_schema().items() if t == pl.String]
    if not strings:
        return set()
    levels = lf.select(pl.col(c).n_unique() for c in strings).collect().row(0, named=True)
    return {c for c, n in levels.items() if n <= MAX_MODE_LEVELS}


def total(name):
    """Sum that stays missing when every value is missing."""
    return pl.when(pl.col(name).count() > 0).then(pl.col(name).sum())


def depth1_exprs(schema, modes):
    out = [pl.len().alias("count")]
    for name, dtype in schema.items():
        if name in KEYS or name in CONTEXT:
            continue
        col = pl.col(name)
        if dtype == pl.String:
            out.append(col.drop_nulls().n_unique().alias(f"{name}__nunique"))
            if name in modes:
                out.append(col.drop_nulls().mode().sort().first().alias(f"{name}__mode"))
        elif dtype == pl.Boolean:
            out.append(col.mean().cast(pl.Float32).alias(f"{name}__mean"))
        else:
            out += [col.max().alias(f"{name}__max"), col.min().alias(f"{name}__min")]
            if not (name.endswith("D") or YEAR.search(name)):
                out.append(col.mean().cast(pl.Float32).alias(f"{name}__mean"))
            if name.endswith("A"):
                out.append(total(name).cast(pl.Float32).alias(f"{name}__sum"))
    return out


def across_contracts(contracts, stats):
    """Second stage of depth 2: max, mean and sum of each per-contract statistic."""
    out = [pl.len().alias("count")]
    for name in stats:
        out += [pl.col(name).max().alias(f"{name}__max"),
                pl.col(name).mean().cast(pl.Float32).alias(f"{name}__mean"),
                total(name).alias(f"{name}__sum")]
    return contracts.group_by("case_id").agg(out)


def bureau_a_2(lf):
    dpd = ["pmts_dpd_1073P", "pmts_dpd_303P"]
    collateral = ["collater_valueofguarantee_1124L", "collater_valueofguarantee_876L"]
    names = lf.collect_schema().names()
    late = pl.any_horizontal(pl.col(c).fill_null(0) > 0 for c in dpd)
    exprs = [pl.when(pl.sum_horizontal(pl.col(c).count() for c in dpd) > 0)
             .then(late.sum()).alias("months_late")]
    exprs += [pl.col(c).max().alias(f"{c}__max")
              for c in dpd + ["pmts_overdue_1140A", "pmts_overdue_1152A"] if c in names]
    for c in collateral:
        if c in names:
            exprs += [pl.col(c).max().alias(f"{c}__max"), total(c).alias(f"{c}__sum")]
    exprs += [pl.col(c).drop_nulls().n_unique().alias(f"{c}__nunique")
              for c in names if c.startswith("collater") and c not in collateral]
    contracts = lf.group_by("case_id", "num_group1").agg(exprs)
    return across_contracts(contracts, [c for c in contracts.collect_schema().names()
                                        if c not in KEYS])


def applprev_2(lf):
    cats = ["cacccardblochreas_147M", "credacc_cards_status_52L"]
    contracts = lf.group_by("case_id", "num_group1").agg(
        pl.len().alias("records"),
        *[pl.col(c).drop_nulls().n_unique().alias(f"{c}__nunique") for c in cats])
    out = [pl.len().alias("count")]
    for c in ["records"] + [f"{c}__nunique" for c in cats]:
        out += [pl.col(c).sum().alias(f"{c}__sum"), pl.col(c).max().alias(f"{c}__max")]
    return contracts.group_by("case_id").agg(out)


def bureau_b_2(lf):
    dpd, overdue, date = "pmts_dpdvalue_108P", "pmts_pmtsoverdue_635A", "pmts_date_1107D"
    contracts = lf.group_by("case_id", "num_group1").agg(
        pl.col(dpd).max().alias(f"{dpd}__max"), total(dpd).alias(f"{dpd}__sum"),
        pl.col(overdue).max().alias(f"{overdue}__max"), total(overdue).alias(f"{overdue}__sum"),
        ((pl.col(dpd).fill_null(0) > 0) | (pl.col(overdue).fill_null(0) > 0)).sum().alias("late"),
        pl.col(date).min().alias(f"{date}__days_min"), pl.col(date).max().alias(f"{date}__days_max"))
    stats = [c for c in contracts.collect_schema().names() if c not in KEYS]
    return across_contracts(contracts, stats)


def aggregate(root, table, base, after, unparsed):
    paths = shard_paths(root, table)
    modes = low_cardinality(paths, table, base) if table in DEPTH1 else set()
    parts = []
    # No case_id spans two shards (Phase 0 probe), so shard-wise aggregation is exact.
    for path in paths:
        raw = scan(path, table, base)
        names = raw.collect_schema().names()
        if table == "credit_bureau_a_2":
            for kind, year, month, values in [
                    ("active", "pmts_year_1139T", "pmts_month_158T",
                     ["pmts_dpd_1073P", "pmts_overdue_1140A"]),
                    ("closed", "pmts_year_507T", "pmts_month_706T",
                     ["pmts_dpd_303P", "pmts_overdue_1152A"])]:
                if year in names and month in names:
                    ahead = ((pl.col(year) - pl.col("decision").dt.year()) * 12
                             + pl.col(month) - pl.col("decision").dt.month())
                    count_after(after, f"{table}__pmts_year_month", raw, ahead)
                    paid = pl.any_horizontal(pl.col(c).is_not_null() for c in values if c in names)
                    count_after(after, f"{table}__{kind}_payments", raw.filter(paid), ahead)
        lf = transform(raw)
        dates = [c for c, t in raw.collect_schema().items() if c.endswith("D") and t == pl.String]
        if dates:
            counts = [frame.select(pl.col(dates).count()).collect().row(0) for frame in (raw, lf)]
            for name, before, parsed in zip(dates, *counts):
                if before != parsed:
                    key = f"{table}__{name}"
                    unparsed[key] = unparsed.get(key, 0) + before - parsed
        for name in names:
            if name.endswith("D") and name in lf.collect_schema().names():
                count_after(after, f"{table}__{name}", lf, pl.col(name))
        if table in DEPTH0:
            out = lf.drop(CONTEXT)
        elif table == "person_1":
            applicant = lf.filter(pl.col("num_group1") == 0).drop("num_group1", *CONTEXT)
            out = lf.group_by("case_id").agg(pl.len().alias("count")).join(
                applicant, on="case_id", how="left")
        elif table == "credit_bureau_a_2":
            out = bureau_a_2(lf)
        elif table == "applprev_2":
            out = applprev_2(lf)
        elif table == "credit_bureau_b_2":
            out = bureau_b_2(lf)
        else:
            out = lf.group_by("case_id").agg(depth1_exprs(lf.collect_schema(), modes))
        parts.append(out.collect())
        print(table, path.name, parts[-1].shape, flush=True)
    frame = pl.concat(parts, how="diagonal_relaxed")
    return frame.rename({c: f"{table}__{c}" for c in frame.columns if c != "case_id"})


def build(root):
    base = load_base(root)
    table, after, unparsed = base, {}, {}
    coverage = base.select("case_id")
    for name in DEPTH0 + DEPTH1 + ["person_1"] + DEPTH2:
        part = aggregate(root, name, base, after, unparsed)
        coverage = coverage.with_columns(pl.col("case_id").is_in(part["case_id"].implode()).alias(name))
        table = table.join(part, on="case_id", how="left")
        if table.height != base.height or table["case_id"].n_unique() != base.height:
            raise ValueError(f"{name} broke the one-row-per-case rule")
    return table, {"after_decision": summarise_after(after), "unparsed_dates": unparsed,
                   "coverage": coverage}
