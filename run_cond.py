# -*- coding: utf-8 -*-
"""
Audit experiment (fast version). Run one preprocessing condition per process:
    python run_cond.py <cond_index 1..4>

2 x 2 factorial design (discretisation x imputation) + the header artefact.
5 classifiers x 10 resamples x 10-fold stratified CV.
Pure numpy.
"""
import sys
import os
import json
import csv
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "data", "pima_diabetes.csv")
OUTDIR = os.path.join(HERE, "results")
os.makedirs(OUTDIR, exist_ok=True)

ZERO_AS_MISSING = [1, 2, 3, 4, 5]
N_SEEDS = 10
N_FOLDS = 10
ALGOS = ["NaiveBayes", "DecisionTree", "RandomForest", "SVM_linear", "LogReg"]

raw = np.loadtxt(CSV, delimiter=",")
X_full = raw[:, :8].astype(float)
y_full = raw[:, 8].astype(int)


# ------------------------------------------------------------------ metrics
def auc_score(y, s):
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    combined = np.concatenate([pos, neg])
    order = np.argsort(combined, kind="mergesort")
    vals = combined[order]
    n = len(vals)
    ranks = np.empty(n, float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[j + 1] == vals[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    r_pos = ranks[:len(pos)].sum()
    return (r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def binary_metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    return dict(acc=(tp + tn) / max(len(y), 1) * 100, sens=sens, spec=spec, prec=prec,
                f1=2 * prec * sens / max(prec + sens, 1e-12), tp=tp, tn=tn, fp=fp, fn=fn)


# ------------------------------------------------------------------ prep
def median_impute(X):
    Xc = X.copy()
    for j in ZERO_AS_MISSING:
        col = Xc[:, j]
        med = np.median(col[col > 0])
        col[col == 0] = med
    return Xc


def codes_of(X):
    """Factorise each column to integer codes (NumericToNominal semantics)."""
    out = np.empty(X.shape, np.int16)
    card = []
    for j in range(X.shape[1]):
        uniq, inv = np.unique(X[:, j], return_inverse=True)
        out[:, j] = inv
        card.append(len(uniq))
    return out, card


CONDITIONS = {
    1: ("C1_nominal_zero_767", True, False, True),
    2: ("C2_nominal_imputed_768", True, True, False),
    3: ("C3_numeric_zero_768", False, False, False),
    4: ("C4_numeric_imputed_768", False, True, False),
}
# (name, nominal, impute, drop_first_row)


# ------------------------------------------------------------------ models
def fit_gnb(Xtr, ytr, Xte):
    cls = np.unique(ytr)
    L = []
    for c in cls:
        m = ytr == c
        mu, sd = Xtr[m].mean(0), Xtr[m].std(0) + 1e-9
        L.append(np.log(m.mean()) - 0.5 * np.sum(np.log(2 * np.pi * sd ** 2))
                 - 0.5 * np.sum(((Xte - mu) / sd) ** 2, 1))
    L = np.vstack(L).T
    L -= L.max(1, keepdims=True)
    P = np.exp(L)
    P /= P.sum(1, keepdims=True)
    return P[:, list(cls).index(1)]


def fit_nb_nominal(Ctr, ytr, Cte, card):
    cls = np.unique(ytr)
    L = []
    for c in cls:
        m = ytr == c
        lp = np.full(len(Cte), np.log(m.mean()))
        for j in range(Ctr.shape[1]):
            n_val = card[j]
            cnt = np.bincount(Ctr[m, j], minlength=n_val).astype(float)
            denom = m.sum() + n_val
            lp = lp + np.log((cnt[Cte[:, j]] + 1.0) / denom)
        L.append(lp)
    L = np.vstack(L).T
    L -= L.max(1, keepdims=True)
    P = np.exp(L)
    P /= P.sum(1, keepdims=True)
    return P[:, list(cls).index(1)]


class Node:
    __slots__ = ("feat", "thr", "left", "right", "prob", "nominal", "n")

    def __init__(self):
        self.feat = -1
        self.thr = None
        self.left = None
        self.right = None
        self.prob = 0.5
        self.nominal = False
        self.n = 0


def _split_cont(x, y, min_leaf):
    order = np.argsort(x, kind="mergesort")
    xs, ys = x[order], y[order]
    n = len(xs)
    if n < 2 * min_leaf or xs[0] == xs[-1]:
        return 0.0, None
    csum = np.cumsum(ys, dtype=float)
    nl = np.arange(1, n)
    lp, rp = csum[:-1], csum[-1] - csum[:-1]
    nr = n - nl
    ok = (nl >= min_leaf) & (nr >= min_leaf) & (np.diff(xs) > 0)
    if not ok.any():
        return 0.0, None
    gl = 1 - (lp / nl) ** 2 - ((nl - lp) / nl) ** 2
    gr = 1 - (rp / nr) ** 2 - ((nr - rp) / nr) ** 2
    w = (nl / n) * gl + (nr / n) * gr
    w = np.where(ok, w, np.inf)
    k = int(np.argmin(w))
    pm = ys.mean()
    parent = 1 - pm ** 2 - (1 - pm) ** 2
    return float(parent - w[k]), float((xs[k] + xs[k + 1]) / 2.0)


def _split_nominal(c, y, n_val, min_leaf):
    n = len(y)
    cnt = np.bincount(c, minlength=n_val).astype(float)
    pos = np.bincount(c, weights=y, minlength=n_val)
    ok = (cnt >= min_leaf) & (n - cnt >= min_leaf)
    if not ok.any():
        return 0.0, None
    nl, nr = cnt, n - cnt
    pl = np.divide(pos, nl, out=np.zeros_like(pos), where=nl > 0)
    pr = np.divide(pos.sum() - pos, nr, out=np.zeros_like(pos), where=nr > 0)
    gl = 1 - pl ** 2 - (1 - pl) ** 2
    gr = 1 - pr ** 2 - (1 - pr) ** 2
    w = (nl / n) * gl + (nr / n) * gr
    w = np.where(ok, w, np.inf)
    k = int(np.argmin(w))
    pm = y.mean()
    parent = 1 - pm ** 2 - (1 - pm) ** 2
    return float(parent - w[k]), float(k)


def build(X, y, card, depth, max_depth, min_leaf, nominal, rng, n_feat=None):
    nd = Node()
    nd.n = len(y)
    nd.prob = float(y.mean()) if len(y) else 0.5
    nd.nominal = nominal
    if depth >= max_depth or len(y) < 2 * min_leaf or y.min() == y.max():
        return nd
    p = X.shape[1]
    feats = np.arange(p)
    if n_feat is not None and n_feat < p:
        feats = rng.choice(p, n_feat, replace=False)
    best_g, best_j, best_t = 1e-12, None, None
    for j in feats:
        if nominal:
            g, t = _split_nominal(X[:, j].astype(np.int32), y, card[j], min_leaf)
        else:
            g, t = _split_cont(X[:, j], y, min_leaf)
        if t is not None and g > best_g:
            best_g, best_j, best_t = g, j, t
    if best_j is None:
        return nd
    nd.feat, nd.thr = best_j, best_t
    m = (X[:, best_j] == best_t) if nominal else (X[:, best_j] <= best_t)
    if m.sum() < min_leaf or (~m).sum() < min_leaf:
        nd.feat = -1
        return nd
    nd.left = build(X[m], y[m], card, depth + 1, max_depth, min_leaf, nominal, rng, n_feat)
    nd.right = build(X[~m], y[~m], card, depth + 1, max_depth, min_leaf, nominal, rng, n_feat)
    return nd


def tree_predict(nd, X):
    out = np.empty(len(X))
    stack = [(nd, np.arange(len(X)))]
    while stack:
        node, idx = stack.pop()
        if idx.size == 0:
            continue
        if node.feat < 0:
            out[idx] = node.prob
            continue
        if node.nominal:
            m = X[idx, node.feat] == node.thr
        else:
            m = X[idx, node.feat] <= node.thr
        stack.append((node.left, idx[m]))
        stack.append((node.right, idx[~m]))
    return out


def fit_cart(Xtr, ytr, Xte, card, nominal):
    t = build(Xtr, ytr, card, 0, 20 if nominal else 12, 2, nominal, np.random.default_rng(7))
    return tree_predict(t, Xte)


def fit_rf(Xtr, ytr, Xte, card, nominal, seed, n_trees=100):
    rng = np.random.default_rng(seed)
    k = max(1, int(np.sqrt(Xtr.shape[1])))
    acc = np.zeros(len(Xte))
    for _ in range(n_trees):
        idx = rng.integers(0, len(Xtr), len(Xtr))
        yy = ytr[idx]
        if yy.min() == yy.max():
            acc += yy.mean()
            continue
        t = build(Xtr[idx], yy, card, 0, 18 if nominal else 20, 1, nominal, rng, k)
        acc += tree_predict(t, Xte)
    return acc / n_trees


def fit_lr(Xtr, ytr, Xte, iters=3000, lr=0.5, l2=1e-3):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
    A = np.hstack([(Xtr - mu) / sd, np.ones((len(Xtr), 1))])
    B = np.hstack([(Xte - mu) / sd, np.ones((len(Xte), 1))])
    w = np.zeros(A.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(A @ w)))
        w -= lr * (A.T @ (p - ytr) / len(A) + l2 * w)
    return 1.0 / (1.0 + np.exp(-(B @ w)))


def fit_svm(Xtr, ytr, Xte, C=1.0, epochs=120):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    ys = np.where(ytr == 1, 1.0, -1.0)
    n, d = A.shape
    lam = 1.0 / (C * n)
    w = np.zeros(d)
    t = 0
    for ep in range(epochs):
        for i in np.random.default_rng(ep).permutation(n):
            t += 1
            eta = 1.0 / (lam * t)
            w *= (1 - eta * lam)
            if ys[i] * (A[i] @ w) < 1:
                w += eta * ys[i] * A[i]
    return B @ w


# ------------------------------------------------------------------ CV
def stratified_folds(y, k, seed):
    rng = np.random.default_rng(seed)
    f = np.empty(len(y), int)
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        f[idx] = np.arange(len(idx)) % k
    return f


def main():
    ci = int(sys.argv[1])
    name, nominal, impute, drop_first = CONDITIONS[ci]
    X = X_full[1:] if drop_first else X_full.copy()
    y = y_full[1:] if drop_first else y_full.copy()
    if impute:
        X = median_impute(X)
    if nominal:
        Cx, card = codes_of(X)
        Xd = Cx.astype(float)
    else:
        Xd, card = X, [0] * 8

    print(f"[{name}] n={len(y)} positives={y.sum()} nominal={nominal}", flush=True)
    rows = []
    oof = {}
    t0 = time.time()
    for algo in ALGOS:
        ta = time.time()
        for seed in range(N_SEEDS):
            folds = stratified_folds(y, N_FOLDS, seed)
            score = np.full(len(y), np.nan)
            for f in range(N_FOLDS):
                tr, te = folds != f, folds == f
                if algo == "NaiveBayes":
                    pr = (fit_nb_nominal(Cx[tr], y[tr], Cx[te], card) if nominal
                          else fit_gnb(Xd[tr], y[tr], Xd[te]))
                elif algo == "DecisionTree":
                    pr = fit_cart(Xd[tr], y[tr], Xd[te], card, nominal)
                elif algo == "RandomForest":
                    pr = fit_rf(Xd[tr], y[tr], Xd[te], card, nominal, seed * 100 + f)
                elif algo == "SVM_linear":
                    pr = fit_svm(Xd[tr], y[tr], Xd[te])
                else:
                    pr = fit_lr(Xd[tr], y[tr], Xd[te])
                score[te] = pr
            if algo == "SVM_linear":
                pm = 1.0 / (1.0 + np.exp(-score))
                m = binary_metrics(y, pm)
                br = np.nan
            else:
                m = binary_metrics(y, score)
                br = float(np.mean((score - y) ** 2))
            rows.append(dict(condition=name, algo=algo, seed=seed,
                             auc=auc_score(y, score), brier=br, **m))
            if seed == 0:
                oof[algo] = score.copy()
        a = np.array([r["auc"] for r in rows if r["algo"] == algo])
        b = np.array([r["acc"] for r in rows if r["algo"] == algo])
        print(f"  {algo:14s} AUC {a.mean():.3f}±{a.std():.3f}  ACC {b.mean():.2f}±{b.std():.2f}"
              f"  ({time.time()-ta:.0f}s)", flush=True)

    with open(os.path.join(OUTDIR, f"folds_{name}.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    np.savez(os.path.join(OUTDIR, f"oof_{name}.npz"), y=y, **oof)
    print(f"[{name}] done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
