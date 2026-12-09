# -*- coding: utf-8 -*-
"""Merge fold results, run exact paired tests, draw figures."""
import os
import csv
import json
import itertools
import numpy as np
from collections import defaultdict

D = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(D, "results")
CONDS = ["C1_nominal_zero_767", "C2_nominal_imputed_768",
         "C3_numeric_zero_768", "C4_numeric_imputed_768"]
SHORT = {"C1_nominal_zero_767": "Nominal / zeros",
         "C2_nominal_imputed_768": "Nominal / imputed",
         "C3_numeric_zero_768": "Numeric / zeros",
         "C4_numeric_imputed_768": "Numeric / imputed"}
ALGOS = ["NaiveBayes", "DecisionTree", "RandomForest", "SVM_linear", "LogReg"]
LABEL = {"NaiveBayes": "Naive Bayes", "DecisionTree": "Decision tree",
         "RandomForest": "Random forest", "SVM_linear": "Linear SVM", "LogReg": "Logistic reg."}

rows = []
for c in CONDS:
    with open(os.path.join(D, f"folds_{c}.csv"), encoding="utf-8") as fh:
        rows.extend(list(csv.DictReader(fh)))
for r in rows:
    for k in ("auc", "brier", "acc", "sens", "spec", "prec", "f1"):
        r[k] = float(r[k]) if r[k] not in ("", "nan") else np.nan
    r["seed"] = int(r["seed"])

# ---------------------------------------------------------------- summary
summary = {}
for c in CONDS:
    for a in ALGOS:
        sub = [r for r in rows if r["condition"] == c and r["algo"] == a]
        summary[(c, a)] = dict(
            auc=np.array([r["auc"] for r in sub]),
            acc=np.array([r["acc"] for r in sub]),
            sens=np.array([r["sens"] for r in sub]),
            spec=np.array([r["spec"] for r in sub]),
            f1=np.array([r["f1"] for r in sub]),
            brier=np.array([r["brier"] for r in sub]),
        )

print(f"{'model':16s}" + "".join(f"{c.split('_')[0]:>18s}" for c in CONDS))
for a in ALGOS:
    line = f"{LABEL[a]:16s}"
    for c in CONDS:
        s = summary[(c, a)]
        line += f"  {s['auc'].mean():.3f}/{s['acc'].mean():5.2f}"
    print(line)

print("\nSD of AUC across the 10 resamples:")
for a in ALGOS:
    print(f"  {LABEL[a]:16s} " + "  ".join(
        f"{summary[(c, a)]['auc'].std():.4f}" for c in CONDS))


# ---------------------------------------------------------------- exact Wilcoxon
def wilcoxon_exact(a, b, max_n=16):
    d = np.asarray(a) - np.asarray(b)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return 1.0
    if n > max_n:
        return np.nan
    order = np.argsort(np.abs(d), kind="mergesort")
    ranks = np.empty(n)
    ranks[order] = np.arange(1, n + 1)
    w_obs = ranks[d > 0].sum()
    total = 0
    hit = 0
    for signs in itertools.product([0, 1], repeat=n):
        w = sum(ranks[i] for i in range(n) if signs[i])
        total += 1
        if abs(w - n * (n + 1) / 4) >= abs(w_obs - n * (n + 1) / 4) - 1e-9:
            hit += 1
    return hit / total


def holm(p):
    m = len(p)
    o = np.argsort(p)
    out = np.empty(m)
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * p[i]))
        out[i] = run
    return out


contrasts = [("C1_nominal_zero_767", "C3_numeric_zero_768", "discretisation"),
             ("C3_numeric_zero_768", "C4_numeric_imputed_768", "imputation"),
             ("C1_nominal_zero_767", "C4_numeric_imputed_768", "combined")]
tests = []
for c0, c1, tag in contrasts:
    for a in ALGOS:
        x0, x1 = summary[(c0, a)]["auc"], summary[(c1, a)]["auc"]
        p = wilcoxon_exact(x1, x0)
        tests.append(dict(contrast=tag, model=a,
                          auc_from=float(x0.mean()), auc_to=float(x1.mean()),
                          delta=float(x1.mean() - x0.mean()), p_raw=float(p)))
for tag in ("discretisation", "imputation", "combined"):
    idx = [i for i, t in enumerate(tests) if t["contrast"] == tag]
    adj = holm([tests[i]["p_raw"] for i in idx])
    for i, q in zip(idx, adj):
        tests[i]["p_holm"] = float(q)

print("\n=== paired contrasts (exact Wilcoxon over the 10 resamples, Holm within contrast) ===")
for t in tests:
    print(f"{t['contrast']:15s} {LABEL[t['model']]:14s} "
          f"{t['auc_from']:.3f} -> {t['auc_to']:.3f}  d={t['delta']:+.3f}  "
          f"p_holm={t['p_holm']:.4f}")

with open(os.path.join(D, "summary.json"), "w", encoding="utf-8") as fh:
    json.dump(dict(
        cells={f"{c}|{a}": {k: (float(v.mean()) if k != "n" else int(len(v)))
                            for k, v in s.items()} |
               {k + "_sd": float(v.std()) for k, v in s.items()}
               for (c, a), s in summary.items()},
        tests=tests), fh, indent=2, ensure_ascii=False)

# ---------------------------------------------------------------- figures
from charts import grouped_bars, Canvas

C = {"NaiveBayes": "#1F3A5F", "DecisionTree": "#C9A227", "RandomForest": "#2E7D5B",
     "SVM_linear": "#8B5E9E", "LogReg": "#B3541E"}

series = [(LABEL[a], [summary[(c, a)]["auc"].mean() for c in CONDS],
           [summary[(c, a)]["auc"].std() for c in CONDS]) for a in ALGOS]
grouped_bars(os.path.join(D, "fig1_auc.png"),
             [SHORT[c] for c in CONDS], series,
             ylim=(0.5, 0.97), yticks=[0.5, 0.6, 0.7, 0.8, 0.9],
             ylab="AUC",
             xlab="", title="Discretisation, not imputation, collapses tree-based models",
             w=1080, h=560)

# ---- ROC panels
def roc_curve(y, s):
    thr = np.unique(np.r_[np.inf, s, -np.inf])[::-1]
    fpr, tpr = [0.0], [0.0]
    P, N = (y == 1).sum(), (y == 0).sum()
    for t in np.unique(s)[::-1]:
        pred = s >= t
        fpr.append(((pred) & (y == 0)).sum() / N)
        tpr.append(((pred) & (y == 1)).sum() / P)
    fpr.append(1.0); tpr.append(1.0)
    return np.array(fpr), np.array(tpr)


pair = [("NaiveBayes", "Naive Bayes"), ("RandomForest", "Random forest"),
        ("DecisionTree", "Decision tree"), ("LogReg", "Logistic regression")]
for i, (a, lab) in enumerate(pair):
    cv = Canvas(560, 520)
    cv.axes((0, 1), (0, 1.02), [0, 0.25, 0.5, 0.75, 1.0], [0, 0.25, 0.5, 0.75, 1.0],
            "False positive rate", "True positive rate", yfmt="{:.2f}", xfmt="{:.2f}", title=f"{lab}: nominal (n=767) vs numeric (n=768)")
    cv.d.line([cv.X(0, (0, 1)), cv.Y(0, (0, 1)), cv.X(1, (0, 1)), cv.Y(1, (0, 1))],
              fill=(170, 170, 170), width=1)
    for cond, col, dash, tag in [("C1_nominal_zero_767", "#B3541E", True, "nominal"),
                                 ("C4_numeric_imputed_768", "#1F3A5F", False, "numeric")]:
        z = np.load(os.path.join(D, f"oof_{cond}.npz"))
        yv, sv = z["y"], z[a]
        f_, t_ = roc_curve(yv, sv)
        cv.line(f_, t_, (0, 1), (0, 1.02), col, width=2, dash=dash)
    cv.legend([("nominal encoding", "#B3541E", True),
               ("numeric encoding", "#1F3A5F", False)], "br")
    cv.finish(os.path.join(D, f"fig2_roc_{a}.png"), 560, 520)

# ---- calibration
def reliability(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    xs, ys, ns = [], [], []
    for k in range(bins):
        m = (p >= edges[k]) & (p < edges[k + 1] if k < bins - 1 else p <= 1.0)
        if m.sum() >= 10:
            xs.append(p[m].mean()); ys.append(y[m].mean()); ns.append(m.sum())
    return np.array(xs), np.array(ys), np.array(ns)


for a, lab in [("RandomForest", "Random forest"), ("NaiveBayes", "Naive Bayes")]:
    cv = Canvas(560, 520)
    cv.axes((0, 1), (0, 1.02), [0, 0.25, 0.5, 0.75, 1.0], [0, 0.25, 0.5, 0.75, 1.0],
            "Predicted probability", "Observed frequency", yfmt="{:.2f}", xfmt="{:.2f}", title=f"{lab}: calibration")
    cv.d.line([cv.X(0, (0, 1)), cv.Y(0, (0, 1)), cv.X(1, (0, 1)), cv.Y(1, (0, 1))],
              fill=(170, 170, 170), width=1)
    for cond, col, dash in [("C1_nominal_zero_767", "#B3541E", True),
                            ("C4_numeric_imputed_768", "#1F3A5F", False)]:
        z = np.load(os.path.join(D, f"oof_{cond}.npz"))
        p = z[a]
        if a != "SVM_linear":
            pass
        xs, ys, ns = reliability(z["y"], p)
        cv.line(xs, ys, (0, 1), (0, 1.02), col, width=2, dash=dash)
        cv.markers(xs, ys, (0, 1), (0, 1.02), col, r=3)
    cv.legend([("nominal encoding", "#B3541E", True),
               ("numeric encoding", "#1F3A5F", False)], "tl")
    cv.finish(os.path.join(D, f"fig3_calib_{a}.png"), 560, 520)

print("\nfigures written")
