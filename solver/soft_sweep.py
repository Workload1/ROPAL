# -*- coding: utf-8 -*-
"""Soft-orthogonality family: interpolate the alignment factor between free LS and strict polar.

THE FAMILY
`solver/run_cell.py` solves two arms of the same model. The only difference is the alignment
factor R_v that couples view v's soft assignment Z_v to the consensus Z:

    arm = "ls"     R_v = Z Z_v^T  (free: R is unconstrained)
    arm = "polar"  R_v = polar(Z Z_v^T)  (strict: R^T R = I, a row-orthonormal rotation)

Both are the endpoints of a one-parameter family that shrinks the singular values of
B_v = Z Z_v^T towards 1:

    R_v(gamma) = U diag((sigma_i + gamma) / (1 + gamma)) V^T,   B_v = U diag(sigma) V^T

    gamma = 0    ->  R_v = B_v            (identical to arm="ls")
    gamma = inf  ->  R_v = U V^T = polar  (identical to arm="polar")

gamma is what the solver uses internally; the reported axis is

    w = gamma / (1 + gamma)     so   w = 0 is free-LS and w = 1 is the strict ROPAL end.

`shrink(M, gamma)` is the exact solution of
`min_R ||R - B||_F^2 + gamma * dist(R, {row-orthonormal})^2`, so every w in [0, 1] is a point of
one model family rather than an ad-hoc blend. Only R is shrunk: the anchor basis
`A_v = polar(X_v Z_v^T)` and the consensus `Z = polar(sum_v R_v Z_v)` stay polar factors, which
is what keeps `A_v^T A_v = I` and `Z Z^T = I_k` — the invariants the closed forms rely on.

    python -m solver.soft_sweep --config configs/datasets/ccv.json --w 0.5
    python -m solver.soft_sweep --config configs/datasets/iaprtc12.json --w 1
    python -m solver.soft_sweep --config configs/datasets/YTF10.json --w 0.3 \
        --data /path/to/YTF10.mat            # if the file is not in data/

For w = 0 and w = 1 the script also prints the difference from the values recorded in the
configuration (`winners.ls.expected_acc` / `winners.polar.expected_acc`) and exits 0 when both
are within `--tol` (default 0.05 accuracy points), 1 otherwise. Interior w has no recorded
reference, so the exit code is always 0 there.

ENDPOINT NON-UNIQUENESS (why w=0/w=1 can sit slightly off the published value)
The two endpoints are only unique up to the non-uniqueness of the two polar decompositions the
pipeline runs at initialisation: the anchor basis comes from a QR of the cluster centres
(`initialize_anchors`, and the QR sign convention is not fixed), and the first consensus is a
polar factor (`Z = polar(...)`, whose left singular vectors are only determined up to a rotation
on degenerate subspaces). Both are exact in theory, so a different but equally valid choice moves
the fixed point the iteration converges to. Empirically the endpoints of the release pipeline are
reproduced to < 1e-6 on iaprtc12 and CCV; on datasets whose LS-winning key differs from the
polar-winning key (YTF10, YTF20, NUSWIDEOBJ, animals) the w=0 end of a polar-key sweep is the
free-LS arm evaluated at the polar key and therefore differs from the released free-LS number by
design. See `docs/REPRODUCING.md` §4 and §5.

Nothing here changes the behaviour of `solver/run_cell.py`.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

# Pin BLAS/OpenMP to one thread BEFORE numpy/sklearn are imported. k-means and the SVDs then
# reduce in a fixed order, so a cell is reproducible run-to-run: without this, thread-count
# changes the summation order, which moves the fixed point of this non-convex iteration by
# ~0.1-0.3 accuracy points. (solver/run_cell.py is left untouched; its default behaviour is
# whatever the caller's BLAS threads give, which is why the two can differ on the same machine.)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from solver.run_cell import (  # noqa: E402
    initialize_anchors,
    load_views,
    mapstd_rows_to_cols,
    metrics,
    polar,
    proj_simplex,
)


# ---------------------------------------------------------------- the one new primitive
def shrink(M, gamma):
    """Shrink the singular values of M towards 1: diag((sigma + gamma) / (1 + gamma)).

    gamma = 0    -> M itself (free alignment factor, the "ls" arm)
    gamma = inf  -> U V^T, i.e. `polar(M)` (strict row-orthonormal factor, the "polar" arm)
    """
    U, sig, Vt = np.linalg.svd(M, full_matrices=False)
    if math.isinf(gamma):
        return U @ Vt
    s = (np.asarray(sig, dtype=float) + gamma) / (1.0 + gamma)
    return (U * s) @ Vt


def gamma_of_w(w):
    """w in [0, 1] -> gamma in [0, inf]; w = 1 is the strict end (gamma = inf)."""
    w = float(w)
    if not (0.0 <= w <= 1.0):
        raise ValueError("w must lie in [0, 1], got %r" % (w,))
    return math.inf if w >= 1.0 else w / (1.0 - w)


def fit_soft(Xd, y, k, m, lam, iters, init, w):
    """Same iteration as `run_cell.fit`, with R_v = shrink(Z Z_v^T, gamma(w)).

    `fit(Xd, y, k, m, lam, iters, init, "ls")` and `fit(..., "polar")` are recovered at
    w = 0 and w = 1 respectively. Returns the consensus factor Z (k x n).
    """
    gamma = gamma_of_w(w)
    V, n = len(Xd), y.size
    A = [initialize_anchors(Xd[i].T, m, seed=0) for i in range(V)]
    Zi = [proj_simplex(A[i].T @ Xd[i]) for i in range(V)]
    if init == "eye":
        p0 = np.zeros((k, n))
        p0[:, :k] = np.eye(k)
        Z = np.linalg.svd(p0.T, full_matrices=False)[0].T.copy()
    else:
        Z = np.linalg.svd(np.random.default_rng(7).standard_normal((n, k)),
                          full_matrices=False)[0].T.copy()
    av = np.ones(V) / V
    for _ in range(iters):
        for i in range(V):
            A[i] = polar(Xd[i] @ Zi[i].T)
        R = [shrink(Z @ Zi[j].T, gamma) for j in range(V)]
        for a in range(V):
            b = (av[a] ** 2 * (A[a].T @ Xd[a]) + lam * (R[a].T @ Z)) / (av[a] ** 2 + lam)
            Zi[a] = proj_simplex(b)
        Z = polar(sum(R[i] @ Zi[i] for i in range(V)))
        ev = np.maximum(np.array([np.linalg.norm(Xd[i] - A[i] @ Zi[i]) ** 2
                                  for i in range(V)]), 1e-12)
        inv = 1.0 / ev
        av = inv / inv.sum()
    return Z


# ---------------------------------------------------------------- readout + CLI
def readout(Z, y, k, seeds=10):
    """Row-normalised embedding, `seeds` k-means restarts (same readout as run_cell)."""
    F = Z.T
    Fn = F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)
    accs, nmis, purs = [], [], []
    for sd in range(seeds):
        lab = KMeans(n_clusters=k, n_init=10, random_state=sd).fit_predict(Fn)
        acc, nmi, pur = metrics(y, lab)
        accs.append(acc)
        nmis.append(nmi)
        purs.append(pur)
    accs = np.asarray(accs)
    return dict(per_seed=accs.tolist(), ACC=float(accs.mean()),
                sd=float(accs.std(ddof=1)) if accs.size > 1 else 0.0,
                NMI=float(np.mean(nmis)), Pur=float(np.mean(purs)))


def main():
    ap = argparse.ArgumentParser(description="soft-orthogonality sweep on one (dataset, w) cell")
    ap.add_argument("--config", required=True, help="configs/datasets/<name>.json")
    ap.add_argument("--w", type=float, required=True, help="softness in [0, 1]: 0 free-LS, 1 polar")
    ap.add_argument("--data", default=None, help="override the data path in the config")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--tol", type=float, default=0.05,
                    help="allowed |mean ACC - expected| in points at the two endpoints")
    ap.add_argument("--json", default=None, help="also write the record to this JSON file")
    a = ap.parse_args()

    cfg = json.loads(Path(a.config).read_text(encoding="utf-8"))
    win = cfg["winners"]["polar"]
    path = Path(a.data) if a.data else (REPO / cfg["file"])
    if not path.exists():
        raise SystemExit("data file not found: %s\nsee docs/DATASETS.md, or pass --data" % path)

    print("dataset   : %s  (n=%d, k=%d, V=%d)" % (cfg["name"].upper(), cfg["n"], cfg["k"],
                                                  len(cfg.get("views", [])) or 0))
    print("config    : winners.polar  m/k=%.2f (m=%d)  lambda=%g  sweeps=%d  init=%s"
          % (win["mult"], win["m"], win["lam"], win["iters"], win["init"]))
    print("cell      : w=%.4f  ->  gamma=%s" % (
        a.w, "inf" if math.isinf(gamma_of_w(a.w)) else "%.6g" % gamma_of_w(a.w)))
    print("data      : %s" % path)
    t0 = time.time()

    Xs, y = load_views(path, cfg["format"])
    k = int(np.unique(y).size)
    m = int(win["m"])
    if k != cfg["k"]:
        print("warning   : config says k=%d, data has k=%d" % (cfg["k"], k))
    print("loaded    : n=%d  V=%d  dims=%s" % (y.size, len(Xs), [x.shape[1] for x in Xs]))

    Xd = [mapstd_rows_to_cols(x.T) for x in Xs]
    Z = fit_soft(Xd, y, k, m, win["lam"], win["iters"], win["init"], a.w)
    met = readout(Z, y, k, a.seeds)

    print("per-seed  : " + " ".join("%.4f" % v for v in met["per_seed"]))
    print("ACC       : mean %.6f   sd %.4f" % (met["ACC"], met["sd"]))
    print("NMI       : %.4f      Purity: %.4f" % (met["NMI"], met["Pur"]))
    print("elapsed   : %.1f s" % (time.time() - t0))

    rc = 0
    for wend, arm in ((0.0, "ls"), (1.0, "polar")):
        if abs(a.w - wend) > 1e-9:
            continue
        exp = cfg["winners"][arm]["expected_acc"]
        d = met["ACC"] - exp
        # The sweep always runs the POLAR key, so w=1 trivially uses the polar winner's key.
        # At w=0 the recorded value belongs to the LS winner, which may be a different key.
        lsw, pow_ = cfg["winners"]["ls"], cfg["winners"]["polar"]
        same_key = (arm == "polar") or (int(lsw["m"]) == int(pow_["m"])
                                        and float(lsw["lam"]) == float(pow_["lam"])
                                        and int(lsw["iters"]) == int(pow_["iters"])
                                        and lsw["init"] == pow_["init"])
        print("endpoint  : w=%.0f == arm %-5s  expected %.6f  difference %+.6f  (tol %.3f)"
              % (wend, arm, exp, d, a.tol))
        if not same_key:
            # The recorded value belongs to the arm's OWN winning key; this sweep runs the
            # polar key, so at w=0 it reports the free-LS arm at the polar key. A gap here is the
            # single-key limitation, not a numerical failure -- say so instead of crying wolf.
            print("            note: the free-LS winner uses a different key (m=%d lambda=%g"
                  " iters=%d init=%s) than the polar winner, so this cell is the free-LS arm"
                  " AT THE POLAR KEY; a gap vs expected_acc is expected by construction"
                  " (docs/REPRODUCING.md section 4)." % (lsw["m"], lsw["lam"], lsw["iters"],
                                                         lsw["init"]))
        elif abs(d) > a.tol:
            print("            <-- OUT OF TOL for the same key: the polar decompositions of the"
                  " anchor QR / first consensus are not unique, see docs/REPRODUCING.md section 4.")
            rc = 1
    if not any(abs(a.w - x) <= 1e-9 for x in (0.0, 1.0)):
        print("endpoint  : interior w, no recorded reference (free-LS %.4f / ROPAL %.4f)"
              % (cfg["winners"]["ls"]["expected_acc"], cfg["winners"]["polar"]["expected_acc"]))

    if a.json:
        json.dump(dict(dataset=cfg["name"], w=a.w, gamma=("inf" if math.isinf(gamma_of_w(a.w))
                                                         else gamma_of_w(a.w)),
                       m=m, lam=win["lam"], T=win["iters"], init=win["init"], **met),
                  open(a.json, "w", encoding="utf-8"), indent=1)
        print("wrote     : %s" % a.json)
    return rc


if __name__ == "__main__":
    sys.exit(main())
