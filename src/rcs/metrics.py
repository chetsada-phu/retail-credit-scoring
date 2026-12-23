"""AUC, Gini, KS, PR-AUC and the competition's stability metric."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def scores(y, p):
    y = np.asarray(y)
    if y.min() == y.max():
        return {"cases": len(y), "defaults": int(y.sum()), "auc": None, "gini": None, "ks": None,
                "pr_auc": None, "default_rate": float(y.mean())}
    auc = float(roc_auc_score(y, p))
    fpr, tpr, _ = roc_curve(y, p)
    return {"cases": len(y), "defaults": int(y.sum()), "auc": auc, "gini": 2 * auc - 1,
            "ks": float(np.max(tpr - fpr)), "pr_auc": float(average_precision_score(y, p)),
            "default_rate": float(y.mean())}


def stability(weekly):
    """mean(gini) + 88*min(0, slope) - 0.5*std(residuals), as on the competition's Evaluation page."""
    used = [w for w in weekly if w["gini"] is not None]
    week = np.array([w["week"] for w in used], dtype=float)
    gini = np.array([w["gini"] for w in used])
    slope, intercept = np.polyfit(week, gini, 1)
    residuals = gini - (slope * week + intercept)
    return float(gini.mean() + 88.0 * min(0.0, slope) - 0.5 * residuals.std())


def evaluate(y, p, week):
    y, p, week = np.asarray(y), np.asarray(p), np.asarray(week)
    by_week = [{"week": int(w), **scores(y[week == w], p[week == w])} for w in np.unique(week)]
    return {
        "overall": scores(y, p),
        "stability": stability(by_week),
        "by_week": by_week,
        "single_class_weeks": [w["week"] for w in by_week if w["gini"] is None],
        "weeks_under_20_defaults": [w["week"] for w in by_week if w["defaults"] < 20],
    }


def bootstrap_gini_diff(y, p_a, p_b, reps=500, seed=2026):
    """95% interval of Gini(a) - Gini(b), resampling the same rows for both."""
    y, p_a, p_b = np.asarray(y), np.asarray(p_a), np.asarray(p_b)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(reps):
        i = rng.integers(0, len(y), len(y))
        diffs.append(2 * (roc_auc_score(y[i], p_a[i]) - roc_auc_score(y[i], p_b[i])))
    low, high = np.percentile(diffs, [2.5, 97.5])
    point = 2 * (roc_auc_score(y, p_a) - roc_auc_score(y, p_b))
    return {"difference": float(point), "low": float(low), "high": float(high), "reps": reps, "seed": seed}
