# -*- coding: utf-8 -*-
"""Faithful Python port of the official SMVAGC-SF release (github.com/wangsiwei2010/SMVAGC-SF).

Why a port and not a MATLAB run: the server has neither MATLAB nor Octave, and the paper's numeric results table
did not survive PDF text extraction. The authors' own .m files are therefore the specification, and this module
follows them line by line rather than following the paper's prose, because in two places the two disagree:

  * the paper writes the alignment constraint as R^T R = I, while the code builds R = U V^T from svd(Z Zi^T)
    with the economy SVD, which gives R R^T = I_k (k x m, orthonormal ROWS). The code is followed here.
  * the paper writes the simplex Lagrange multiplier as eta = (1 + K^T 1)/n, using n; the code's projection
    solves for the multiplier numerically against the constraint sum(x) = 1, using the length of the vector.
    The code is followed here.

What is reproduced exactly:
  initialize.m      kmeans(m) then orth(C')', i.e. A_i has orthonormal columns               -> anchors()
  algo_qp_cons.m    the five alternating updates, the objective, and the stopping rule        -> algo_qp_cons()
  EProjSimplex_new.m the Newton projection onto {x >= 0, 1'x = k}                            -> eproj_simplex()
  run.m             anchor grid [1,2,5]*k per view, lambda in 10^[0..3], best of the grid     -> run_grid()
  myNMIACCwithmean.m  row-normalise Z, then 50 k-means runs with one replicate, averaged      -> cluster_metrics()

The verification target is the number the paper states in prose for NGs: 64.27 / 68.80 / 64.61 / 42.87 on
ACC / NMI / Purity / F-score. If the port reproduces those, the base is trusted; if it does not, the port is
wrong and nothing built on it is meaningful.
"""
import itertools
import os
import sys

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score
from scipy.optimize import linear_sum_assignment


# ------------------------------------------------------------------ dataset

def load_ngs(path):
    """Load the authors' NGs.mat (MATLAB v7.3 / HDF5); requires h5py and the file is not shipped here.

    Kept because it documents the orientation convention of the original release; the reproduction path
    in this repository never calls it (the NGs benchmark is not redistributed).

    MATLAB v7.3 stores arrays transposed relative to their mathematical shape, so each view comes out of HDF5 as
    d x n and is transposed to n x d here, which is the orientation run.m assumes before it calls mapstd(X',0,1).
    """
    import h5py
    with h5py.File(path, 'r') as f:
        Y = np.asarray(f['Y'][()]).ravel()
        refs = np.asarray(f['X'][()]).ravel()
        Xs = []
        for r in refs:
            Xs.append(np.asarray(f[r][()]).T.copy())
    return Xs, Y.astype(int)


# ------------------------------------------------------------------ the authors' projection

def eproj_simplex(v, k=1.0):
    """Projection onto {x >= 0, 1'x = k}, as implemented in EProjSimplex_new.m.

    The reference uses a Newton iteration on the multiplier. It is reproduced literally, including its tolerance
    and iteration cap, so that the port matches the authors' numbers rather than merely solving the same problem
    by a different route.
    """
    v = np.asarray(v, dtype=np.float64).ravel()
    n = v.size
    v0 = v - v.mean() + k / n
    vmin = v0.min()
    if vmin < 0:
        f = 1.0
        lam = 0.0
        ft = 1
        x = None
        while abs(f) > 1e-10:
            v1 = v0 - lam
            pos = v1 > 0
            npos = pos.sum()
            g = -float(npos)
            f = float(v1[pos].sum()) - k
            lam = lam - f / g
            ft += 1
            if ft > 100:
                x = np.maximum(v1, 0.0)
                break
        if x is None:
            x = np.maximum(v1, 0.0)
        return x
    return v0


# ------------------------------------------------------------------ anchors

def initialize_anchors(X, m, seed=0):
    """initialize.m: kmeans(m) on the view, then orth(C')' so the anchors have orthonormal columns.

    Returns A of shape d x m, matching A{i} after the transpose applied in algo_qp_cons.m.
    """
    km = KMeans(n_clusters=int(m), n_init=30, max_iter=200, random_state=seed).fit(X)
    C = km.cluster_centers_                      # m x d
    if C.shape[1] >= m:
        Q, _ = np.linalg.qr(C.T)                 # orth(C'), d x m
        C = Q.T                                  # m x d
    return np.ascontiguousarray(C.T)             # d x m


def mapstd_rows_to_cols(Xtd):
    """mapstd(X',0,1): standardise each ROW of X' (i.e. each feature) to mean 0 and std 1."""
    mu = Xtd.mean(1, keepdims=True)
    sd = Xtd.std(1, ddof=1, keepdims=True)
    sd = np.where(sd <= 0, 1.0, sd)
    return (Xtd - mu) / sd


# ------------------------------------------------------------------ the algorithm

def algo_qp_cons(Xs, Y, lam, d, mvec, max_iter=50, seed=0, verbose=False):
    """algo_qp_cons.m, ported.

    Xs   : list of n x d_i matrices
    Y    : n labels
    lam  : the lambda hyper-parameter
    d    : the consensus dimension, set to k in run.m
    mvec : anchor count per view
    Returns (Z, alpha, obj, iters) with Z of shape k x n.
    """
    V = len(Xs)
    n = Y.size
    k = int(np.unique(Y).size)
    assert k == d, 'run.m sets d = (1)*k, so the consensus dimension equals the class count'

    # ---- initialisation, exactly as in the reference
    p = np.zeros((k, n))
    p[:, :k] = np.eye(k)
    U, _, _ = np.linalg.svd(p.T, full_matrices=False)
    Z = U.T.copy()                                    # k x n, orthonormal rows

    A, Xd, Zi = [], [], []
    for i, Xv in enumerate(Xs):
        Ai = initialize_anchors(Xv, mvec[i], seed=seed)          # d_i x m_i
        Xd.append(mapstd_rows_to_cols(Xv.T))                      # d_i x n
        M = Ai.T @ Xd[i]                                          # m_i x n
        cols = np.empty_like(M)
        for j in range(n):
            cols[:, j] = eproj_simplex(M[:, j], 1.0)
        Zi.append(cols)
        A.append(Ai)

    alpha = np.ones(V) / V
    obj = []
    it = 0
    while True:
        it += 1

        # 1) A_i : max Tr(A_i^T X_i Z_i^T) s.t. orthonormal columns
        for i in range(V):
            C = Xd[i] @ Zi[i].T                                   # d_i x m_i
            Uc, _, Vc = np.linalg.svd(C, full_matrices=False)
            A[i] = Uc @ Vc

        # 2) R_i : max Tr(R_i Z Z_i^T), economy SVD gives R R^T = I_k
        R = []
        for j in range(V):
            Uc, _, Vc = np.linalg.svd(Z @ Zi[j].T, full_matrices=False)
            R.append(Uc @ Vc)

        # 3) Z_i : closed form per column, then simplex projection
        for a in range(V):
            M = (alpha[a] ** 2 * (A[a].T @ Xd[a]) + lam * (R[a].T @ Z)) / (alpha[a] ** 2 + lam)
            cols = np.empty_like(M)
            for j in range(n):
                cols[:, j] = eproj_simplex(M[:, j], 1.0)
            Zi[a] = cols

        # 4) Z : orthonormal rows, best rank-k approximation of sum R_i Z_i
        part1 = sum(R[i] @ Zi[i] for i in range(V))
        Uc, _, Vc = np.linalg.svd(part1, full_matrices=False)
        Z = Uc @ Vc

        # 5) alpha from the reconstruction losses
        P = np.array([np.linalg.norm(Xd[i] - A[i] @ Zi[i]) ** 2 for i in range(V)])
        P = np.maximum(P, 1e-12)
        inv = P ** -1
        alpha = inv / inv.sum()

        term1 = sum(alpha[i] ** 2 * np.linalg.norm(Xd[i] - A[i] @ Zi[i]) ** 2 for i in range(V))
        term2 = lam * sum(np.linalg.norm(R[i] @ Zi[i] - Z) ** 2 for i in range(V))
        obj.append(float(term1 + term2))

        if verbose:
            print('    iter %2d  obj=%.6f  alpha=%s' % (it, obj[-1], np.array2string(alpha, precision=4)))

        if it > 9:
            if obj[-2] != 0 and abs((obj[-2] - obj[-1]) / obj[-2]) < 1e-6:
                break
            if it > max_iter or obj[-1] < 1e-10:
                break
        elif it > max_iter:
            break
    return Z, alpha, obj, it


# ------------------------------------------------------------------ metrics

def clustering_metrics(Y, lab):
    """ACC (Hungarian), NMI, Purity and pairwise F-score, matching Clustering8Measure.m's four reported metrics."""
    Y = np.asarray(Y).ravel()
    lab = np.asarray(lab).ravel()
    yc, yi = np.unique(Y, return_inverse=True)
    lc, li = np.unique(lab, return_inverse=True)
    M = np.zeros((yc.size, lc.size), dtype=np.int64)
    np.add.at(M, (yi, li), 1)
    r, c = linear_sum_assignment(-M)
    acc = 100.0 * M[r, c].sum() / Y.size
    pur = 100.0 * M.max(0).sum() / Y.size
    nmi = 100.0 * normalized_mutual_info_score(Y, lab)
    # pairwise F-score
    tp = float((M * (M - 1) / 2.0).sum())
    a = float((M.sum(1) * (M.sum(1) - 1) / 2.0).sum())
    b = float((M.sum(0) * (M.sum(0) - 1) / 2.0).sum())
    prec = tp / a if a > 0 else 0.0
    rec = tp / b if b > 0 else 0.0
    f = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return dict(ACC=acc, NMI=nmi, Purity=pur, Fscore=100.0 * f)


def cluster_metrics(Z, Y, n_runs=50, seed=0):
    """myNMIACCwithmean.m: row-normalise Z', then average the metrics over 50 single-replicate k-means runs."""
    U = Z.T                                                       # n x k
    nrm = np.linalg.norm(U, axis=1, keepdims=True)
    U = U / np.where(nrm <= 0, 1.0, nrm)
    k = int(np.unique(Y).size)
    acc = []
    for r in range(n_runs):
        lab = KMeans(n_clusters=k, n_init=1, max_iter=100, random_state=seed + r).fit_predict(U)
        m = clustering_metrics(Y, lab)
        acc.append([m['ACC'], m['NMI'], m['Purity'], m['Fscore']])
    a = np.array(acc)
    return a.mean(0), a.std(0)


# ------------------------------------------------------------------ the grid from run.m

def run_grid(Xs, Y, anchor_mult=(1, 2, 5), lambdas=(1, 10, 100, 1000), verbose=True):
    """run.m traverses anchor counts [1,2,5]*k for EVERY view and lambda in 10^[0..3], then reports the grid best."""
    k = int(np.unique(Y).size)
    V = len(Xs)
    per_view_opts = [[int(m * k) for m in anchor_mult]] * V
    combos = list(itertools.product(*per_view_opts))
    best = None
    rows = []
    for mvec in combos:
        for lam in lambdas:
            Z, alpha, obj, it = algo_qp_cons(Xs, Y, lam, k, mvec)
            mean, std = cluster_metrics(Z, Y)
            rows.append(dict(mvec=mvec, lam=lam, iters=it, obj=obj[-1] if obj else float('nan'),
                             acc=mean[0], nmi=mean[1], pur=mean[2], f=mean[3], alpha=alpha))
            if verbose:
                print('  anchors=%-16s lam=%-6g it=%2d  ACC=%6.2f NMI=%6.2f Pur=%6.2f F=%6.2f'
                      % (str(mvec), lam, it, mean[0], mean[1], mean[2], mean[3]))
                sys.stdout.flush()
            if best is None or mean[0] > best['acc']:
                best = rows[-1]
    return best, rows


def load_views_mat(path):
    """Load a MAT file with v1..vV (n x d_v) and y (n x 1), i.e. the format of data/<name>.mat."""
    from scipy.io import loadmat
    d = loadmat(path)
    keys = sorted((k for k in d if k.startswith('v') and k[1:].isdigit()), key=lambda k: int(k[1:]))
    Xs = [np.asarray(d[k], dtype=float) for k in keys]
    y = np.asarray(d.get('y', d.get('Y'))).ravel()
    return Xs, y.astype(int)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='Run the SMVAGC-SF grid on a MAT file with v1..vV and y.')
    ap.add_argument('--data', required=True, help='e.g. data/YTF10.mat (not shipped; see docs/DATASETS.md)')
    a = ap.parse_args()
    Xs, Y = load_views_mat(a.data)
    print('n=%d V=%d dims=%s k=%d' % (Y.size, len(Xs), [x.shape[1] for x in Xs], len(np.unique(Y))))
    best, rows = run_grid(Xs, Y)
    print('\nBEST over the grid: anchors=%s lam=%g  ACC=%.2f NMI=%.2f Pur=%.2f F=%.2f'
          % (str(best['mvec']), best['lam'], best['acc'], best['nmi'], best['pur'], best['f']))
