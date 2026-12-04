# -*- coding: utf-8 -*-
"""Run one cell of Table I/II from a dataset configuration file.

Everything that identifies a cell lives in configs/datasets/<name>.json: the data file, the
shape, the preprocessing rule, and the winning configuration for each alignment arm together with
the accuracy the paper reports for it.

    python -m solver.run_cell --config configs/datasets/ccv.json --arm polar
    python -m solver.run_cell --config configs/datasets/ccv.json --arm ls
    python -m solver.run_cell --config configs/datasets/YTF10.json --arm polar \
        --data /path/to/YTF10.mat            # if the file is not in data/

The script prints the ten per-seed accuracies, their mean, NMI and Purity, and the difference
from the value recorded in the configuration. It exits 0 when the difference is within
`--tol` (default 0.05 accuracy points), 1 otherwise.

Formats supported (`format` field):
    "views"  MAT v5 with v1..vV (n x d_v) and y (n x 1)   -- the seven benchmark exports
    "cell"   MAT v5 with X (1 x V cell of n x d_v) and Y  -- the circulated CCV release
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score

REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- primitives
def polar(M):
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ Vt


def proj_simplex(M):
    M = np.asarray(M, float)
    m, n = M.shape
    S = np.sort(M, axis=0)[::-1]
    css = np.cumsum(S, axis=0) - 1.0
    idx = np.arange(1, m + 1).reshape(-1, 1)
    rho = np.clip((S - css / idx > 0).sum(axis=0), 1, m)
    theta = css[rho - 1, np.arange(n)] / rho
    W = np.maximum(M - theta.reshape(1, -1), 0.0)
    s = W.sum(axis=0, keepdims=True)
    return W / np.where(s <= 0, 1.0, s)


def mapstd_rows_to_cols(Xtd):
    mu = Xtd.mean(1, keepdims=True)
    sd = Xtd.std(1, ddof=1, keepdims=True)
    return (Xtd - mu) / np.where(sd <= 0, 1.0, sd)


def initialize_anchors(X, m, seed=0):
    km = KMeans(n_clusters=int(m), n_init=30, max_iter=200, random_state=seed).fit(X)
    C = km.cluster_centers_
    if C.shape[1] >= m:
        Q, _ = np.linalg.qr(C.T)
        C = Q.T
    return np.ascontiguousarray(C.T)


def metrics(y, lab):
    yc, yi = np.unique(y, return_inverse=True)
    lc, li = np.unique(lab, return_inverse=True)
    M = np.zeros((yc.size, lc.size), dtype=np.int64)
    np.add.at(M, (yi, li), 1)
    r, c = linear_sum_assignment(-M)
    return (100.0 * M[r, c].sum() / y.size,
            100.0 * normalized_mutual_info_score(y, lab),
            100.0 * M.max(0).sum() / y.size)


# ---------------------------------------------------------------- data
def load_views(path, fmt):
    d = loadmat(path)
    if fmt == "cell":
        Xs = [np.asarray(z, dtype=float) for z in d["X"].ravel()]
        y = np.asarray(d.get("Y", d.get("y"))).ravel()
    else:
        keys = sorted((k for k in d if k.startswith("v") and k[1:].isdigit()),
                      key=lambda k: int(k[1:]))
        Xs = [np.asarray(d[k], dtype=float) for k in keys]
        y = np.asarray(d.get("y", d.get("Y"))).ravel()
    return Xs, y.astype(int) if y.dtype.kind in "fiu" else y


# ---------------------------------------------------------------- the method
def fit(Xd, y, k, m, lam, iters, init, arm):
    V, n = len(Xd), y.size
    A = [initialize_anchors(Xd[i].T, m, seed=0) for i in range(V)]
    Zi = [proj_simplex(A[i].T @ Xd[i]) for i in range(V)]
    if init == "eye":
        p0 = np.zeros((k, n)); p0[:, :k] = np.eye(k)
        Z = np.linalg.svd(p0.T, full_matrices=False)[0].T.copy()
    else:
        Z = np.linalg.svd(np.random.default_rng(7).standard_normal((n, k)),
                          full_matrices=False)[0].T.copy()
    coef, av = lam, np.ones(V) / V
    for _ in range(iters):
        for i in range(V):
            A[i] = polar(Xd[i] @ Zi[i].T)
        if arm == "ls":
            H = [Zi[j] @ Z.T for j in range(V)]
        else:
            R = [polar(Z @ Zi[j].T) for j in range(V)]
        for a in range(V):
            if arm == "ls":
                b = (av[a] ** 2 * (A[a].T @ Xd[a]) + coef * (H[a] @ Z)) / (av[a] ** 2 + coef)
            else:
                b = (av[a] ** 2 * (A[a].T @ Xd[a]) + coef * (R[a].T @ Z)) / (av[a] ** 2 + coef)
            Zi[a] = proj_simplex(b)
        if arm == "ls":
            Z = polar(sum(H[i].T @ Zi[i] for i in range(V)))
        else:
            Z = polar(sum(R[i] @ Zi[i] for i in range(V)))
        ev = np.maximum(np.array([np.linalg.norm(Xd[i] - A[i] @ Zi[i]) ** 2
                                  for i in range(V)]), 1e-12)
        inv = 1.0 / ev
        av = inv / inv.sum()
    return Z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="configs/datasets/<name>.json")
    ap.add_argument("--arm", choices=["polar", "ls"], required=True)
    ap.add_argument("--data", default=None, help="override the data path in the config")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--tol", type=float, default=0.05,
                    help="allowed |mean ACC - expected| in percentage points")
    a = ap.parse_args()

    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    win = cfg["winners"][a.arm]
    path = Path(a.data) if a.data else (REPO / cfg["file"])
    if not path.exists():
        raise SystemExit("data file not found: %s\nsee docs/DATASETS.md, or pass --data" % path)

    print("dataset   : %s  (n=%d, k=%d, V=%d)" % (cfg["name"].upper(), cfg["n"], cfg["k"],
                                                  len(cfg.get("views", [])) or 0))
    print("config    : arm=%s  m/k=%.2f (m=%d)  lambda=%g  sweeps=%d  init=%s"
          % (a.arm, win["mult"], win["m"], win["lam"], win["iters"], win["init"]))
    print("data      : %s" % path)
    t0 = time.time()

    Xs, y = load_views(path, cfg["format"])
    k = int(np.unique(y).size)
    m = int(win["m"])
    if k != cfg["k"]:
        print("warning   : config says k=%d, data has k=%d" % (cfg["k"], k))
    print("loaded    : n=%d  V=%d  dims=%s" % (y.size, len(Xs), [x.shape[1] for x in Xs]))

    Xd = [mapstd_rows_to_cols(x.T) for x in Xs]
    Z = fit(Xd, y, k, m, win["lam"], win["iters"], win["init"], a.arm)

    F = Z.T
    Fn = F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)
    accs, nmis, purs = [], [], []
    for sd in range(a.seeds):
        lab = KMeans(n_clusters=k, n_init=10, random_state=sd).fit_predict(Fn)
        acc, nmi, pur = metrics(y, lab)
        accs.append(acc); nmis.append(nmi); purs.append(pur)
    accs = np.array(accs)
    mean = accs.mean()
    exp = win["expected_acc"]
    print("per-seed  : " + " ".join("%.4f" % v for v in accs))
    print("ACC       : mean %.6f   sd %.4f   min %.4f   max %.4f" % (mean, accs.std(ddof=1), accs.min(), accs.max()))
    print("NMI       : %.4f      Purity: %.4f" % (np.mean(nmis), np.mean(purs)))
    print("expected  : %.6f   (difference %+.6f, tolerance %.3f)" % (exp, mean - exp, a.tol))
    print("elapsed   : %.1f s" % (time.time() - t0))
    return 0 if abs(mean - exp) <= a.tol else 1


if __name__ == "__main__":
    sys.exit(main())
