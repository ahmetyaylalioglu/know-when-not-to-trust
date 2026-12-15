"""Evaluation metrics (BRIEF §7). p = predicted P(fail), y = 1 for a true failure.
Threshold chosen on VALIDATION only (max F1), then applied to test.
silent-failure rate = true failures predicted OK without abstaining / all true failures (abstain=None: no abstention).
false-alarm rate    = true nominals predicted FAIL / all true nominals.
AURC: risk-coverage curve, ranking by confidence max(p, 1-p) (or a given score); risk = error rate at threshold t."""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score


def pick_threshold(p_val, y_val):
    ts = np.unique(np.r_[p_val, 0.5]); best = (-1, 0.5)
    for t in ts:
        f = f1_score(y_val, p_val >= t, zero_division=0)
        if f > best[0]: best = (f, t)
    return float(best[1])


def aurc(p, y, t, conf=None):
    pred = (p >= t).astype(int); err = (pred != y).astype(float)
    conf = np.maximum(p, 1 - p) if conf is None else conf
    order = np.argsort(-conf); e = err[order]
    risk = np.cumsum(e) / np.arange(1, len(e) + 1)
    return float(risk.mean())


def evaluate(p, y, t, abstain=None):
    p, y = np.asarray(p, float), np.asarray(y, int)
    ab = np.zeros(len(p), bool) if abstain is None else np.asarray(abstain, bool)
    pred = (p >= t).astype(int)
    fail, nom = y == 1, y == 0
    out = dict(n=len(y), auroc=float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan"),
               auprc=float(average_precision_score(y, p)) if len(set(y)) > 1 else float("nan"),
               f1=float(f1_score(y, pred, zero_division=0)), threshold=t,
               silent_failure_rate=float((fail & (pred == 0) & ~ab).sum() / max(fail.sum(), 1)),
               false_alarm_rate=float((nom & (pred == 1) & ~ab).sum() / max(nom.sum(), 1)),
               abstain_rate=float(ab.mean()), aurc=aurc(p, y, t))
    return out


def per_type(p, y, types, t, nominal="nominal"):
    """AUROC of each failure type vs nominal, and its silent-failure rate."""
    types = np.asarray(types); res = {}
    for k in sorted(set(types) - {nominal}):
        m = (types == nominal) | (types == k)
        res[k] = dict(auroc=float(roc_auc_score(y[m], p[m])), silent=float(((p[types == k]) < t).mean()), n=int((types == k).sum()))
    return res
