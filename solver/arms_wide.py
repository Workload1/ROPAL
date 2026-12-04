# -*- coding: utf-8 -*-
"""All three alignment arms on the SAME wide grid, with the anchor constraint's feasibility enforced explicitly.

WHY THIS REPLACES THE OLD TABLE
The previous three-arm comparison used m in {1,2,5,8}k and lambda in {1,10,100,1e3} over 15 iterations. The wide search
showed that every dataset's optimum lies OUTSIDE that box (in_old = N for all four), by +1.95 to +6.92 points. So the old
table was an oracle for its grid, not for the model, and comparing arms inside it compared them where none of them works.

FEASIBILITY
The model constrains A_v^T A_v = I_m with A_v of size d_v x m, which has no solution when m > d_v. On Caltech101-20 the
view dimensions are [48, 40, 254, 1984, 512, 928] with k = 20, so m = 5k = 100 is already infeasible for the 40- and
48-dimensional views. The previous table's m = 8k cells were therefore not instances of the model at all. Here m is capped
at min_v d_v, and every skipped cell is recorded rather than silently dropped, because a reader has to know which part of
the grid the numbers came from.

ARMS
    polar      R_v = polar(Z Z_v^T), lambda tuned over the wide grid
    ls         H_v = Z_v Y^T by normal equations, unconstrained   (the closest prior work's alignment)
    pf         R_v = polar(Z Z_v^T) with the coefficient pinned to 1, so nothing is tuned but m and the readout
"""
import argparse
import json
import os
import sys

import numpy as np
from sklearn.cluster import KMeans

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from solver.smvagc_sf import clustering_metrics, initialize_anchors, mapstd_rows_to_cols  # noqa: E402

KM_SEEDS = tuple(range(10))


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


def polar(M):
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ Vt


def fit(Xd, y, k, m, lam, iters, init, arm):
    V, n = len(Xd), y.size
    A = [initialize_anchors(Xd[i].T, m, seed=0) for i in range(V)]
    Zi = [proj_simplex(A[i].T @ Xd[i]) for i in range(V)]
    if init == 'eye':
        p0 = np.zeros((k, n)); p0[:, :k] = np.eye(k)
        Z = np.linalg.svd(p0.T, full_matrices=False)[0].T.copy()
    else:
        Z = np.linalg.svd(np.random.default_rng(7).standard_normal((n, k)), full_matrices=False)[0].T.copy()
    coef = 1.0 if arm == 'pf' else lam
    av = np.ones(V) / V
    trace = []
    for _ in range(iters):
        for i in range(V):
            A[i] = polar(Xd[i] @ Zi[i].T)
        if arm == 'ls':
            # H_v = Z_v Y^T by normal equations; the consensus takes the place of Y. Unconstrained, so no polar.
            H = [Zi[j] @ Z.T for j in range(V)]
        else:
            R = [polar(Z @ Zi[j].T) for j in range(V)]
        for a in range(V):
            if arm == 'ls':
                # no R_v at all: the alignment pulls toward the row space of Z through H_v Z
                b = (av[a] ** 2 * (A[a].T @ Xd[a]) + coef * (H[a] @ Z)) / (av[a] ** 2 + coef)
            else:
                b = (av[a] ** 2 * (A[a].T @ Xd[a]) + coef * (R[a].T @ Z)) / (av[a] ** 2 + coef)
            Zi[a] = proj_simplex(b)
        if arm == 'ls':
            Z = polar(sum(H[i].T @ Zi[i] for i in range(V)))
        else:
            Z = polar(sum(R[i] @ Zi[i] for i in range(V)))
        ev = np.maximum(np.array([np.linalg.norm(Xd[i] - A[i] @ Zi[i]) ** 2 for i in range(V)]), 1e-12)
        inv = 1.0 / ev
        av = inv / inv.sum()
        al = (sum(np.linalg.norm(Zi[i] - (H[i] @ Z if arm == 'ls' else R[i].T @ Z)) ** 2 for i in range(V))
              if True else 0.0)
        trace.append(float(sum(av[i] ** 2 * np.sum((Xd[i] - A[i] @ Zi[i]) ** 2) for i in range(V)) + coef * al))
    F = Z.T
    Fn = F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)
    a = [float(clustering_metrics(y, KMeans(n_clusters=k, n_init=10, random_state=sd).fit_predict(Fn))['ACC'])
         for sd in KM_SEEDS]
    mono = all(trace[i + 1] <= trace[i] + 1e-6 * max(1.0, abs(trace[i])) for i in range(len(trace) - 1))
    return float(np.mean(a)), float(np.std(a, ddof=1)), mono, a


if __name__ == '__main__':
    from solver.run_cell import load_views

    ap = argparse.ArgumentParser(description='Run one arm on one MAT file and record the ten-readout result.')
    ap.add_argument('--data', required=True, help='e.g. data/CCV.mat (shipped) or data/YTF10.mat (not shipped)')
    ap.add_argument('--ds', default=None, help='dataset name for the record (default: file stem)')
    ap.add_argument('--format', default='views', choices=['views', 'cell'])
    ap.add_argument('--arm', required=True, choices=['polar', 'ls', 'pf'])
    ap.add_argument('--mult', type=float, required=True, help='anchor multiplier m/k')
    ap.add_argument('--lam', type=float, required=True)
    ap.add_argument('--iters', type=int, required=True)
    ap.add_argument('--init', required=True, choices=['eye', 'rand'])
    ap.add_argument('--out', default=None, help='output JSON (default: print to stdout)')
    a = ap.parse_args()

    Xs, y0 = load_views(a.data, a.format)
    k = int(np.unique(y0).size)
    Xd = [mapstd_rows_to_cols(z.T) for z in Xs]
    m = max(1, int(round(a.mult * k)))
    dmin = int(min(X.shape[0] for X in Xd))
    ds = a.ds or os.path.splitext(os.path.basename(a.data))[0]
    rec = dict(ds=ds, arm=a.arm, k=k, m_mult=a.mult, m=m, lam=a.lam, iters=a.iters, init=a.init, dmin=dmin)
    if m > dmin:
        rec['feasible'] = False
        rec['note'] = 'k <= m <= min_v d_v violated'
    else:
        mu, sd, mono, accs = fit(Xd, y0, k, m, a.lam, a.iters, a.init, a.arm)
        rec.update(feasible=True, mean=mu, sd=sd, monotone=mono, accs=accs)
    if a.out:
        json.dump(rec, open(a.out, 'w', encoding='utf-8'), indent=1)
    else:
        print(json.dumps(rec, indent=1))
