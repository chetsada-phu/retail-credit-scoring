"""How much do bureau events dated after the decision matter? Frozen model, validation only."""
import json

import polars as pl

from rcs.features import LAST_TRAIN_WEEK, aggregate, apply_rules, blank, build, load_base, months_ahead, scan, shard_paths
from rcs.metrics import scores
from rcs.models import predict_lgbm, refit_frozen
from rcs.screens import pool

TABLE = "credit_bureau_a_1"
# event: (year, month, value, columns that describe it)
EVENTS = {
    "active_max_dpd": ("dpdmaxdateyear_596T", "dpdmaxdatemonth_89T", "dpdmax_139P", []),
    "active_max_overdue": ("overdueamountmaxdateyear_2T", "overdueamountmaxdatemonth_365T",
                           "overdueamountmax_155A", ["overdueamountmax2_14A", "overdueamountmax2date_1142D"]),
    "closed_max_dpd": ("dpdmaxdateyear_896T", "dpdmaxdatemonth_442T", "dpdmax_757P", []),
    "closed_max_overdue": ("overdueamountmaxdateyear_994T", "overdueamountmaxdatemonth_284T",
                           "overdueamountmax_35A", ["overdueamountmax2_398A", "overdueamountmax2date_1002D"]),
}


def present(names):
    return {k: v for k, v in EVENTS.items() if all(c in names for c in v[:3])}


def is_late_event(year, month, value):
    return ((months_ahead(year, month) > 0) & (pl.col(value) > 0)).fill_null(False)


def blank_late(lf):
    names = lf.collect_schema().names()
    for year, month, value, more in present(names).values():
        columns = [c for c in [year, month, value, *more] if c in names]
        lf = lf.with_columns(blank(columns, is_late_event(year, month, value)))
    return lf


def exposure(root, base):
    """Records and cases with a dated, non-zero maximum, and how many of those are late."""
    counts, ids = {}, {}
    for path in shard_paths(root, TABLE):
        lf = apply_rules(scan(path, TABLE, base), TABLE, root, base)
        for label, (year, month, value, _) in present(lf.collect_schema().names()).items():
            valued = lf.filter((pl.col(value) > 0) & pl.col(year).is_not_null() & pl.col(month).is_not_null())
            rows = valued.select("case_id", "WEEK_NUM", late=is_late_event(year, month, value)).collect()
            for window, part in [("train", rows.filter(pl.col("WEEK_NUM") <= LAST_TRAIN_WEEK)),
                                 ("validation", rows.filter(pl.col("WEEK_NUM") > LAST_TRAIN_WEEK))]:
                key = (label, window)
                seen = counts.setdefault(key, [0, 0])
                seen[0] += part.height
                seen[1] += int(part["late"].sum())
                cases = ids.setdefault(key, [set(), set()])
                cases[0].update(part["case_id"].to_list())
                cases[1].update(part.filter("late")["case_id"].to_list())
    table = [{"event": label, "window": window, "records": n, "late_records": late,
              "cases": len(ids[label, window][0]), "late_cases": len(ids[label, window][1])}
             for (label, window), (n, late) in counts.items()]
    affected = set().union(*(late for (_, window), (_, late) in ids.items() if window == "validation"))
    return table, affected


def run(root, out_path, min_cell=20):
    table, _ = build(root, rules=True)
    lgbm = CONFIG["lgbm"]  # CONFIG is written into the script by kernels/build.py
    _, validation, booster = refit_frozen(table, CONFIG)
    base = load_base(root)
    altered = aggregate(root, TABLE, base, {}, {}, True, extra=blank_late)
    old = [c for c in table.columns if c.startswith(f"{TABLE}__")]
    changed = table.drop(old).join(altered, on="case_id", how="left", maintain_order="left")
    changed = pool(changed.filter(pl.col("WEEK_NUM") > LAST_TRAIN_WEEK), lgbm["levels"])
    if changed["case_id"].to_list() != validation["case_id"].to_list():
        raise ValueError("validation rows changed order")
    y = validation["target"].to_numpy()
    before = predict_lgbm(booster, validation, lgbm["features"], lgbm["levels"])
    after = predict_lgbm(booster, changed, lgbm["features"], lgbm["levels"])
    records, affected = exposure(root, base)
    hit = validation["case_id"].is_in(list(affected)).to_numpy()
    groups = {name: ({"cases": int(mask.sum()), "default_rate": float(y[mask].mean())}
                     if mask.sum() >= min_cell else None)
              for name, mask in [("affected", hit), ("unaffected", ~hit)]}
    report = {"exposure": records, "validation_groups": groups,
              "gini_before": scores(y, before)["gini"], "gini_after": scores(y, after)["gini"]}
    with open(out_path, "w") as f:
        json.dump(report, f)
    print("gini", report["gini_before"], report["gini_after"])
