"""Calibrated PD, approval policy, simulated profit and reason codes. Rules: docs/plan.md, section 9."""
import json

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

from rcs.features import LAST_TRAIN_WEEK, build, count_after, load_base, months_ahead, scan, shard_paths, summarise_after
from rcs.models import matrix, refit_frozen

# Illustrative, per unit of exposure. Fixed before any result.
ASSUMPTIONS = {"revenue": 0.18, "funding": 0.05, "operating": 0.03, "lgd": 0.60}
SENSITIVITY = {"lgd": [0.40, 0.80], "revenue": [0.12, 0.24], "funding": [0.03, 0.08],
               "default_multiplier": [1.25, 1.5]}
CALIBRATION_SPLIT = 62  # first check: fit on weeks up to this one, test on the later ones

REASONS = {
    "late_payments": """avgdpdtolclosure24_3658938P maxdpdtolerance_577P dpdmax_139P
        pctinstlsallpaidlate1d_3546856L maxdbddpdtollast12m_3658940P avgdbddpdlast24m_3658932P
        pctinstlsallpaidlate6d_3546844L daysoverduetolerancedd_3976961L maxdpdlast24m_143P
        numinstlswithdpd10_728L overdueamountmax2_14A dpdmaxdateyear_596T maxdbddpdtollast6m_4187119P
        avgmaxdpdlast9m_3716943P overdueamountmax2date_1142D datelastinstal40dpd_247D
        datelastunpaid_3546854D maxdbddpdlast1m_3658939P avgdbddpdlast3m_4187120P
        mindbddpdlast24m_3658935P maxdpdinstlnum_3546846P posfpd30lastmonth_3976960P
        posfpd10lastmonth_333P""",
    "repayment_record": """pctinstlsallpaidearl3d_427L numinstpaidearly3d_3546850L
        numinstpaidearly5d_1087L amtinstpaidbefduel24m_4187115A cntpmts24_3658933L totalsettled_863A
        dtlastpmtallstes_3545839D dtlastpmt_581D numpmtchanneldd_318L maxinstallast24m_3658928A
        avginstallast24m_3658937A""",
    "previous_applications": """status_219L lastrejectreason_759M lastst_736L numrejects9m_859L
        lastcancelreason_561M rejectreasonclient_4145042M lastrejectcredamount_222A rejectreason_755M
        lastrejectcommoditycat_161M numnotactivated_1143L lastapprcredamount_781A
        lastapprcommoditycat_1041M credacc_status_367L""",
    "recent_enquiries": """days120_123L days30_165L days360_512L numcontrs3months_479L
        lastapplicationdate_877D applications30d_658L firstquarter_103L secondquarter_766L
        thirdquarter_1082L fourthquarter_440L""",
    "current_debt": """credlmt_935A totalamount_996A maxdebt4_972A residualamount_856A
        instlamount_768A outstandingamount_362A numberofoutstandinstls_59L numberofinstls_320L
        credacc_actualbalance_314A outstandingdebt_522A currdebtcredtyperange_828A
        maxoutstandbalancel12m_4187113A avgoutstandbalancel6m_4187114A numactivecredschannel_414L
        numactiverelcontr_750L""",
    "credit_history": """numberofcontrsvalue_358L dateofcredstart_739D dateofcredend_289D
        firstnonzeroinstldate_307D firstdatedue_489D openingdate_857D numinstls_657L pmtnum_254L
        pmtnum_8L applprev_2.records validfrom_1069D description_351M subjectrole_93M
        financialinstitution_591M""",
    "loan_terms": """price_1097A annuity_780A annuitynextmonth_57A disbursedcredamount_1113A
        credamount_590A downpmt_134A downpmt_116A annuity_853A maxannuity_4075009A monthsannuity_845L
        inittransactionamount_650A inittransactioncode_279L credtype_587L credtype_322L nominalrate_281L
        annualeffectiverate_63L periodicityofpmts_837L disbursementtype_67L isbidproduct_390L
        cardtype_51L""",
    "income_and_tax": """tax_registry.amount tax_registry.count maininc_215A mainoccupationinc_384A
        mainoccupationinc_437A byoccupationinc_3656910L empl_industry_691L pmtaverage_3A""",
    "contact_details": """mobilephncnt_593L sellerplacecnt_915L sellerplacescnt_216L homephncnt_628L
        clientscnt_1022L clientscnt_533L clientscnt_100L clientscnt_887L clientscnt_157L
        clientscnt12m_3712952L clientscnt3m_3712950L clientscnt6m_3712949L clientscnt_1071L
        clientscnt_1130L clientscnt_304L clientscnt_946L applicationscnt_464L applicationscnt_1086L
        applicationscnt_629L applicationscnt_867L""",
    "application_details": "person_1.count typesuite_864L twobodfilling_608L",
}
GROUP_OF = {column: group for group, columns in REASONS.items() for column in columns.split()}


def reason_group(feature):
    table, column = feature.split("__")[:2]
    return GROUP_OF.get(f"{table}.{column}") or GROUP_OF.get(column)


def breakeven(a):
    return (a["revenue"] - a["funding"] - a["operating"]) / (a["revenue"] + a["lgd"])


def loan_values(a):
    return a["revenue"] - a["funding"] - a["operating"], a["lgd"] + a["funding"] + a["operating"]


def logistic(z):
    return 1 / (1 + np.exp(-z))


def calibrate(raw, y):
    fit = LogisticRegression(penalty=None, max_iter=1000).fit(raw.reshape(-1, 1), y)
    return {"slope": float(fit.coef_[0, 0]), "intercept": float(fit.intercept_[0])}


def apply_calibration(cal, raw):
    return logistic(cal["slope"] * raw + cal["intercept"])


def calibration_metrics(y, p):
    """slope 1 and intercept 0 mean the probabilities need no further correction."""
    p = np.clip(p, 1e-7, 1 - 1e-7)
    again = calibrate(np.log(p / (1 - p)), y)
    return {"cases": len(y), "observed": float(np.mean(y)), "expected": float(p.mean()),
            "brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, p)), **again}


def reliability(y, p):
    order = np.argsort(p, kind="stable")
    return [{"decile": i + 1, "cases": len(rows), "expected": float(p[rows].mean()),
             "observed": float(y[rows].mean())} for i, rows in enumerate(np.array_split(order, 10))]


def policy(y, p, cutoff, a, default_multiplier=1.0, approved=None):
    """Profit is per 1,000 applications, in units of one loan's exposure."""
    p = np.minimum(p * default_multiplier, 1.0)
    approved = p < cutoff if approved is None else approved
    gain, loss = loan_values(a)
    return {"cutoff": float(cutoff), "approval_rate": float(approved.mean()),
            "bad_rate": float(y[approved].mean()) if approved.any() else None,
            "expected_per_1000": float(np.sum((1 - p[approved]) * gain - p[approved] * loss) / len(y) * 1000),
            "realised_per_1000": float(np.sum(np.where(y[approved] == 1, -loss, gain)) / len(y) * 1000)}


def approval_curve(y, p, a):
    order = np.argsort(p, kind="stable")
    out = []
    for step in range(1, 21):
        approved = np.zeros(len(y), bool)
        approved[order[:round(step * len(y) / 20)]] = True
        out.append(policy(y, p, p[approved].max(), a, approved=approved))
    return out


def sensitivity(y, p, a):
    """One assumption at a time, with the cutoff held and re-derived."""
    frozen = breakeven(a)
    scenarios = [("base", None)] + [(name, v) for name, values in SENSITIVITY.items() for v in values]
    out = []
    for name, value in scenarios:
        assumed = {**a, name: value} if name in a else a
        multiplier = value if name == "default_multiplier" else 1.0
        held = policy(y, p, frozen, assumed, multiplier, approved=p < frozen)
        derived = policy(y, p, breakeven(assumed), assumed, multiplier)
        if name == "default_multiplier":  # outcomes under a higher default rate were never observed
            held["realised_per_1000"] = derived["realised_per_1000"] = None
            held["bad_rate"] = derived["bad_rate"] = None
        out.append({"assumption": name, "value": value, "held": held, "rederived": derived})
    return out


def by_week(y, p, week, cutoff, min_cell):
    out = []
    for w in np.unique(week):
        here = week == w
        approved = p[here] < cutoff
        shown = min(approved.sum(), (~approved).sum()) >= min_cell
        out.append({"week": int(w), "cases": int(here.sum()), "expected_defaults": float(p[here].sum()),
                    "observed_defaults": int(y[here].sum()) if y[here].sum() >= min_cell else None,
                    "approval_rate": float(approved.mean()) if shown else None,
                    "bad_rate": float(y[here][approved].mean()) if shown else None})
    return out


def reason_frequencies(contrib, x, features, min_cell=20):
    """contrib, x: declined cases x features. Only counts of codes are returned."""
    groups = [reason_group(f) or "other" for f in features]  # a test keeps the real list mapped
    names = sorted(set(groups))
    totals = np.column_stack([contrib[:, [g == n for g in groups]].sum(axis=1) for n in names])
    ranked = np.argsort(-totals, axis=1, kind="stable")[:, :4]
    principal, any_of_four = {}, {}
    for row, order in enumerate(ranked):
        for rank, j in enumerate(order):
            if totals[row, j] <= 0:
                break
            members = [i for i, g in enumerate(groups) if g == names[j]]
            main = max(members, key=lambda i: contrib[row, i])
            code = names[j] + (", information missing" if np.isnan(x[row, main]) else "")
            any_of_four[code] = any_of_four.get(code, 0) + 1
            if rank == 0:
                principal[code] = principal.get(code, 0) + 1

    def shown(counts):
        return {k: v for k, v in sorted(counts.items(), key=lambda kv: -kv[1]) if v >= min_cell}

    return {"declined": len(contrib), "principal": shown(principal), "any_of_four": shown(any_of_four)}


def late_events(root):
    """Diagnostic: year and month of past maximum delinquency that fall after the decision, train only."""
    base = load_base(root, LAST_TRAIN_WEEK)
    pairs = {
        "active_max_dpd": ("dpdmaxdateyear_596T", "dpdmaxdatemonth_89T"),
        "active_max_overdue": ("overdueamountmaxdateyear_2T", "overdueamountmaxdatemonth_365T"),
        "closed_max_dpd": ("dpdmaxdateyear_896T", "dpdmaxdatemonth_442T"),
        "closed_max_overdue": ("overdueamountmaxdateyear_994T", "overdueamountmaxdatemonth_284T"),
    }
    stats = {}
    for path in shard_paths(root, "credit_bureau_a_1"):
        lf = scan(path, "credit_bureau_a_1", base)
        names = lf.collect_schema().names()
        for label, (year, month) in pairs.items():
            if year in names and month in names:
                count_after(stats, label, lf, months_ahead(year, month))
    return summarise_after(stats)


def report_for(table, config, min_cell=20):
    train, validation, booster = refit_frozen(table, config)
    lgbm = config["lgbm"]
    features = lgbm["features"]
    x = matrix(validation, features, lgbm["levels"])
    raw = booster.predict(x, raw_score=True)
    y, week = validation["target"].to_numpy(), validation["WEEK_NUM"].to_numpy()

    early = week <= CALIBRATION_SPLIT
    check = {}
    if early.any() and (~early).any():
        first = calibrate(raw[early], y[early])
        late_p = apply_calibration(first, raw[~early])
        check = {"fit": first, "uncalibrated": calibration_metrics(y[~early], logistic(raw[~early])),
                 "calibrated": calibration_metrics(y[~early], late_p), "deciles": reliability(y[~early], late_p),
                 "by_week": by_week(y[~early], late_p, week[~early], breakeven(ASSUMPTIONS), min_cell)}
    cal = calibrate(raw, y)
    p = apply_calibration(cal, raw)
    cutoff = breakeven(ASSUMPTIONS)
    declined = p >= cutoff
    contrib = booster.predict(x[declined], pred_contrib=True)[:, :-1] if declined.any() else np.empty((0, len(features)))
    return {
        "assumptions": ASSUMPTIONS,
        "frozen": {"calibration": cal, "cutoff": cutoff,
                   "train_raw_score_quantiles": dict(zip(
                       ["p01", "p10", "p25", "p50", "p75", "p90", "p99"],
                       np.quantile(booster.predict(matrix(train, features, lgbm["levels"]), raw_score=True),
                                   [.01, .1, .25, .5, .75, .9, .99]).tolist()))},
        "time_split_check": check,
        "validation_in_sample": {"uncalibrated": calibration_metrics(y, logistic(raw)),
                                 "calibrated": calibration_metrics(y, p), "deciles": reliability(y, p),
                                 "by_week": by_week(y, p, week, cutoff, min_cell)},
        "policy": {"at_cutoff": policy(y, p, cutoff, ASSUMPTIONS),
                   "approve_everyone": policy(y, p, np.inf, ASSUMPTIONS),
                   "curve": approval_curve(y, p, ASSUMPTIONS),
                   "sensitivity": sensitivity(y, p, ASSUMPTIONS)},
        "reasons": reason_frequencies(contrib, x[declined], features, min_cell),
    }


def run(root, out_path, min_cell=20):
    table, _ = build(root, rules=True)
    report = report_for(table, CONFIG, min_cell)  # CONFIG is written into the script by kernels/build.py
    report["late_events"] = late_events(root)
    import lightgbm
    import sklearn
    report["versions"] = {"lightgbm": lightgbm.__version__, "sklearn": sklearn.__version__,
                          "polars": pl.__version__, "numpy": np.__version__}
    with open(out_path, "w") as f:
        json.dump(report, f)
    print("declined", report["reasons"]["declined"])
