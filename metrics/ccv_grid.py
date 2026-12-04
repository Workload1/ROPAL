# -*- coding: utf-8 -*-
"""CCV candidate grid: ROPAL (polar) and free-LS arms on the main-paper protocol.

DESIGN
- Data: `data/CCV.mat` (shipped). The loader verifies the identity the sources document (n=6773, V=3, each
  d=20, k=20) and refuses anything else. Preprocessing is `mapstd_rows_to_cols` per view; no shuffle (the seven
  reported datasets are not shuffled either).
- Search range (main paper): m/k in {0.5,1,1.5,2,3,5,8,12,16} x lambda in {1e-3..1e6, nine values} x iterations
  {15,50} x init {eye,rand}, filtered by k <= m <= min_v d_v. Here k=20 and min_v d_v=20, so only m/k=1 (m=20) is
  feasible; the other declared multipliers are recorded as infeasible, not run. 36 feasible candidates per arm,
  72 cells.
- Readout: row-normalised embedding, ten k-means seeds 0..9 (n_init=10), mean/sd over the ten.
- Selection by ACC only. PAIR_FIXED = the five unique hyperparameter keys of the m/k=1 dataset-configs in the
  original paired set; seven dataset-configs collapse to five unique keys and occurrences are not counted as
  independent configs. PAIR_EXT = all 36 configs. The two summaries are separate objects and are never pooled.

USAGE
    python -m metrics.ccv_grid --manifest
    python -m metrics.ccv_grid --arm polar --mult 1.0 --lam 10 --iters 50 --init rand
    python -m metrics.ccv_grid --summarize --out runs/ccv_grid_cells/summary.json
"""
import argparse
import json
import math
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

CCV_PATH = os.path.join(REPO, 'data', 'CCV.mat')
CELLS_DIR = os.path.join(REPO, 'runs', 'ccv_grid_cells')
KM_SEEDS = tuple(range(10))
ARMS = ('polar', 'ls')
LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e6)
ITERS = (15, 50)
INITS = ('eye', 'rand')
MULT_DECLARED = (0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 16.0)
MULT_FEASIBLE = (1.0,)
PAIR_FIXED = ((1.0, 10.0, 50, 'rand'), (1.0, 100.0, 50, 'rand'), (1.0, 1000.0, 50, 'eye'),
              (1.0, 1000.0, 15, 'eye'), (1.0, 100.0, 15, 'eye'))
EXPECT_N, EXPECT_V, EXPECT_D, EXPECT_K = 6773, 3, 20, 20
METRIC_KEYS = ('ACC', 'NMI', 'Purity', 'Fscore', 'ARI_raw', 'ARI_pct')


def cell_name(arm, mult, lam, iters, init):
    return 'ccv__%s__m%s__l%g__t%d__%s' % (arm, ('%g' % mult), lam, iters, init)


def load_ccv(path=None):
    """Load data/CCV.mat (cell format) with per-view mapstd and check the documented identity."""
    import numpy as np
    from scipy.io import loadmat
    from solver.smvagc_sf import mapstd_rows_to_cols

    p = path or CCV_PATH
    d = loadmat(p)
    Xs = [np.asarray(z, dtype=float) for z in d['X'].ravel()]
    y = np.asarray(d.get('Y', d.get('y'))).ravel().astype(int)
    Xd = [mapstd_rows_to_cols(z.T) for z in Xs]
    meta = dict(path=p, n=int(y.size), V=len(Xd), dims=[int(x.shape[0]) for x in Xd],
                k=int(np.unique(y).size),
                finite=bool(np.isfinite(y).all() and all(np.isfinite(X).all() for X in Xd)))
    problems = []
    if meta['n'] != EXPECT_N:
        problems.append('n=%d != %d' % (meta['n'], EXPECT_N))
    if meta['V'] != EXPECT_V:
        problems.append('V=%d != %d' % (meta['V'], EXPECT_V))
    if meta['dims'] != [EXPECT_D] * EXPECT_V:
        problems.append('dims=%s != %s' % (meta['dims'], [EXPECT_D] * EXPECT_V))
    if meta['k'] != EXPECT_K:
        problems.append('k=%d != %d' % (meta['k'], EXPECT_K))
    if not meta['finite']:
        problems.append('non-finite features or labels')
    if problems:
        sys.exit('CCV identity check failed: %s' % '; '.join(problems))
    return Xd, y, meta


def write_json_atomic(path, obj):
    tmp = path + '.tmp'
    json.dump(obj, open(tmp, 'w', encoding='utf-8'), indent=1)
    os.replace(tmp, path)


def _proj_simplex(M):
    import numpy as np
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


def _polar(M):
    import numpy as np
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ Vt


def _metrics_of(E, y, k):
    """Ten-seed readout on the row-normalised embedding E (n x k)."""
    import numpy as np
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    from solver.smvagc_sf import clustering_metrics

    En = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-12)
    rows = []
    for sd in KM_SEEDS:
        lab = KMeans(n_clusters=k, n_init=10, random_state=sd).fit_predict(En)
        m = clustering_metrics(y, lab)
        ari = float(adjusted_rand_score(y, lab))
        rows.append(dict(ACC=float(m['ACC']), NMI=float(m['NMI']), Purity=float(m['Purity']),
                         Fscore=float(m['Fscore']), ARI_raw=ari, ARI_pct=100.0 * ari))
    keys = ('ACC', 'NMI', 'Purity', 'Fscore', 'ARI_raw', 'ARI_pct')
    return dict(mean={x: float(np.mean([r[x] for r in rows])) for x in keys},
                sd={x: float(np.std([r[x] for r in rows], ddof=1)) for x in keys},
                per_seed=rows)


def _fit_metrics(Xd, y, k, m, lam, iters, init, arm):
    """Alternating fit of one arm (same updates as solver/arms_wide.py), then the ten-seed readout.

    Returns (metrics, monotone). `arm` is 'polar' (row-orthonormal alignment) or 'ls' (free alignment).
    """
    import numpy as np
    from solver.smvagc_sf import initialize_anchors

    V, n = len(Xd), y.size
    A = [initialize_anchors(Xd[i].T, m, seed=0) for i in range(V)]
    Zi = [_proj_simplex(A[i].T @ Xd[i]) for i in range(V)]
    if init == 'eye':
        p0 = np.zeros((k, n)); p0[:, :k] = np.eye(k)
        Z = np.linalg.svd(p0.T, full_matrices=False)[0].T.copy()
    else:
        Z = np.linalg.svd(np.random.default_rng(7).standard_normal((n, k)),
                          full_matrices=False)[0].T.copy()
    coef = 1.0 if arm == 'pf' else lam
    av = np.ones(V) / V
    trace = []
    for _ in range(iters):
        for i in range(V):
            A[i] = _polar(Xd[i] @ Zi[i].T)
        if arm == 'ls':
            H = [Zi[j] @ Z.T for j in range(V)]
        else:
            R = [_polar(Z @ Zi[j].T) for j in range(V)]
        for a in range(V):
            if arm == 'ls':
                b = (av[a] ** 2 * (A[a].T @ Xd[a]) + coef * (H[a] @ Z)) / (av[a] ** 2 + coef)
            else:
                b = (av[a] ** 2 * (A[a].T @ Xd[a]) + coef * (R[a].T @ Z)) / (av[a] ** 2 + coef)
            Zi[a] = _proj_simplex(b)
        if arm == 'ls':
            Z = _polar(sum(H[i].T @ Zi[i] for i in range(V)))
        else:
            Z = _polar(sum(R[i] @ Zi[i] for i in range(V)))
        ev = np.maximum(np.array([np.linalg.norm(Xd[i] - A[i] @ Zi[i]) ** 2 for i in range(V)]), 1e-12)
        inv = 1.0 / ev
        av = inv / inv.sum()
        al = sum(np.linalg.norm(Zi[i] - (H[i] @ Z if arm == 'ls' else R[i].T @ Z)) ** 2
                 for i in range(V))
        trace.append(float(sum(av[i] ** 2 * np.sum((Xd[i] - A[i] @ Zi[i]) ** 2) for i in range(V))
                           + coef * al))
    mono = all(trace[i + 1] <= trace[i] + 1e-6 * max(1.0, abs(trace[i]))
               for i in range(len(trace) - 1))
    return _metrics_of(Z.T, y, k), mono


def run_cell(args):
    out = os.path.join(args.indir, cell_name(args.arm, args.mult, args.lam, args.iters, args.init) + '.json')
    if os.path.exists(out):
        sys.exit('refusing to overwrite existing cell: %s' % out)
    t0 = time.time()
    Xd, y, meta = load_ccv(args.mat)
    k = meta['k']
    dmin = min(meta['dims'])
    m = int(round(args.mult * k))
    base = dict(ds='CCV', arm=args.arm,
                config=dict(m_mult=args.mult, m=m, lam=args.lam, iters=args.iters, init=args.init,
                            k=k, dmin=dmin, n=meta['n'], V=meta['V']),
                source=dict(path=meta['path']),
                env={v: os.environ.get(v) for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                                                    'MKL_NUM_THREADS')},
                stamp=time.strftime('%Y-%m-%d %H:%M:%S'))
    if not (k <= m <= dmin):
        base.update(status='infeasible', note='k<=m<=min_v d_v violated')
        write_json_atomic(out, base)
        print(json.dumps(dict(cell=os.path.basename(out), status='infeasible')), flush=True)
        return 2
    met, mono = _fit_metrics(Xd, y, k, m, args.lam, args.iters, args.init, args.arm)
    base.update(status='ok', monotone=mono, metrics=met['mean'], metrics_sd=met['sd'],
                per_seed=met['per_seed'], elapsed_s=round(time.time() - t0, 1))
    write_json_atomic(out, base)
    print(json.dumps(dict(cell=os.path.basename(out), status='ok',
                          acc=round(met['mean']['ACC'], 4), nmi=round(met['mean']['NMI'], 4),
                          ari=round(met['mean']['ARI_pct'], 4), elapsed_s=base['elapsed_s'])),
          flush=True)
    return 0


def write_manifest(indir):
    feas = [dict(mult=mu, lam=lam, iters=t, init=ini, feasible=True)
            for mu in MULT_FEASIBLE for lam in LAMBDAS for t in ITERS for ini in INITS]
    infeas = [dict(mult=mu, lam=lam, iters=t, init=ini, feasible=False,
                   reason=('m<k' if round(mu * EXPECT_K) < EXPECT_K else 'm>min_v d_v'))
              for mu in MULT_DECLARED if mu not in MULT_FEASIBLE for lam in LAMBDAS
              for t in ITERS for ini in INITS]
    man = dict(dataset='CCV', source=dict(path=CCV_PATH),
               loaded=dict(n=EXPECT_N, V=EXPECT_V, dims=[EXPECT_D] * EXPECT_V, k=EXPECT_K),
               arms=list(ARMS), declared_multipliers=list(MULT_DECLARED),
               feasible_multipliers=list(MULT_FEASIBLE), lambdas=list(LAMBDAS),
               iters=list(ITERS), inits=list(INITS),
               feasible_candidates_per_arm=len(feas), infeasible_declared_per_arm=len(infeas),
               expected_cells=len(feas) * len(ARMS), infeasible=infeas,
               pair_fixed=[dict(mult=a, lam=b, iters=c, init=d) for a, b, c, d in PAIR_FIXED],
               note='Main-paper preprocessing mapstd per view; no shuffle; only m/k=1 feasible because '
                    'k=min_v d_v=20.')
    write_json_atomic(os.path.join(indir, 'manifest.json'), man)
    print(json.dumps(dict(manifest=os.path.join(indir, 'manifest.json'),
                          expected_cells=man['expected_cells'],
                          infeasible_per_arm=man['infeasible_declared_per_arm'])), flush=True)


def _expected_keys():
    return {(arm, mu, lam, t, ini) for arm in ARMS for mu in MULT_FEASIBLE
            for lam in LAMBDAS for t in ITERS for ini in INITS}


def _check_cell(path, key):
    """Strict per-cell validation: status, ten finite readouts, mean consistent with them."""
    c = json.load(open(path, encoding='utf-8'))
    errs = []
    if c.get('status') != 'ok':
        errs.append('status=%r' % c.get('status'))
    if c.get('arm') != key[0] or not c.get('config'):
        errs.append('identity mismatch')
    else:
        cf = c['config']
        if (cf.get('m_mult'), cf.get('lam'), cf.get('iters'), cf.get('init')) != (key[1], key[2], key[3], key[4]):
            errs.append('config mismatch')
    met = c.get('metrics') or {}
    for k in METRIC_KEYS:
        if not isinstance(met.get(k), (int, float)) or not math.isfinite(met[k]):
            errs.append('metric %s not finite' % k)
    ps = c.get('per_seed') or []
    if not (isinstance(ps, list) and len(ps) == 10):
        errs.append('per_seed length %d != 10' % len(ps))
    else:
        for i, r in enumerate(ps):
            for k in METRIC_KEYS:
                if not isinstance(r.get(k), (int, float)) or not math.isfinite(r[k]):
                    errs.append('per_seed[%d].%s not finite' % (i, k))
        if errs == []:
            mean_acc = sum(r['ACC'] for r in ps) / 10.0
            if abs(mean_acc - met['ACC']) > 1e-9:
                errs.append('ACC mean of per_seed (%.12g) != metrics.ACC (%.12g)'
                            % (mean_acc, met['ACC']))
    return c, errs


def summarize(indir, out):
    import statistics as st
    expected = _expected_keys()
    present = {}
    errs = []
    for f in sorted(os.listdir(indir)):
        if not f.startswith('ccv__') or not f.endswith('.json'):
            continue
        c = json.load(open(os.path.join(indir, f), encoding='utf-8'))
        key = (c.get('arm'), (c.get('config') or {}).get('m_mult'), (c.get('config') or {}).get('lam'),
               (c.get('config') or {}).get('iters'), (c.get('config') or {}).get('init'))
        if key in present:
            errs.append('duplicate key %r' % (key,))
            continue
        present[key] = os.path.join(indir, f)
        want = cell_name(*key) + '.json' if key[0] in ARMS else None
        if want is not None and f != want:
            errs.append('file %s does not match key name %s' % (f, want))
    missing = sorted(expected - set(present))
    extra = sorted(set(present) - expected)
    if missing or extra:
        print(json.dumps(dict(status='incomplete', missing=len(missing), extra=len(extra),
                              missing_examples=[str(x) for x in missing[:3]],
                              extra_examples=[str(x) for x in extra[:3]])), flush=True)
        sys.exit(2)
    cells = {}
    for key, path in present.items():
        c, ce = _check_cell(path, key)
        errs.extend('%r: %s' % (key, e) for e in ce)
        cells[key] = c
    if errs:
        print(json.dumps(dict(status='bad_cells', n=len(errs), examples=errs[:5])), flush=True)
        sys.exit(2)
    best = {}
    for arm in ARMS:
        accs = [(c['metrics']['ACC'], key) for key, c in cells.items() if key[0] == arm]
        accs.sort(key=lambda x: (-x[0], str(x[1])))
        top = accs[0][0]
        ties = [str(k) for a, k in accs if abs(a - top) <= 1e-12]
        c = cells[accs[0][1]]
        best[arm] = dict(config=dict(mult=accs[0][1][1], lam=accs[0][1][2], iters=accs[0][1][3],
                                     init=accs[0][1][4]),
                         ACC=c['metrics']['ACC'], NMI=c['metrics']['NMI'],
                         Purity=c['metrics']['Purity'], ARI_pct=c['metrics']['ARI_pct'], ties=ties)

    def pair_rows(keys):
        rows = []
        for mu, lam, t, ini in keys:
            kp, kl = ('polar', mu, lam, t, ini), ('ls', mu, lam, t, ini)
            if kp not in cells or kl not in cells:
                sys.exit('pair key missing: %r / %r' % (kp, kl))
            dp, dl = cells[kp]['metrics'], cells[kl]['metrics']
            rows.append(dict(config=dict(mult=mu, lam=lam, iters=t, init=ini),
                             polar=dict(ACC=dp['ACC'], NMI=dp['NMI'], ARI_pct=dp['ARI_pct']),
                             ls=dict(ACC=dl['ACC'], NMI=dl['NMI'], ARI_pct=dl['ARI_pct']),
                             diff_ACC=dp['ACC'] - dl['ACC']))
        diffs = [r['diff_ACC'] for r in rows]
        return rows, dict(n=len(diffs), mean=st.mean(diffs),
                          sd=(st.stdev(diffs) if len(diffs) > 1 else None),
                          median=st.median(diffs), n_pos=sum(1 for x in diffs if x > 0),
                          n_neg=sum(1 for x in diffs if x < 0), n_tie=sum(1 for x in diffs if x == 0))
    fixed_rows, fixed_stats = pair_rows(PAIR_FIXED)
    ext_rows, ext_stats = pair_rows([(mu, lam, t, ini) for mu in MULT_FEASIBLE for lam in LAMBDAS
                                     for t in ITERS for ini in INITS])
    if fixed_stats['n'] != len(PAIR_FIXED) or ext_stats['n'] != 36:
        sys.exit('pair coverage wrong: fixed=%d extended=%d' % (fixed_stats['n'], ext_stats['n']))
    summ = dict(dataset='CCV', status='complete', expected_cells=len(expected),
                present_cells=len(cells), best_by_ACC=best,
                best_cell_margin_ACC=best['polar']['ACC'] - best['ls']['ACC'],
                pair_fixed=dict(configs=[dict(mult=a, lam=b, iters=c, init=d)
                                         for a, b, c, d in PAIR_FIXED],
                                rows=fixed_rows, stats=fixed_stats),
                pair_extended=dict(rows=ext_rows, stats=ext_stats),
                selection_metric='ACC', evaluation_metrics=['NMI', 'Purity', 'ARI_pct'],
                note='Both arms use the identical 36-key feasible set; fixed pairs are the five unique m/k=1 '
                     'keys of the original paired set (seven dataset-configs, occurrences not independent); '
                     'extended pairs are all 36 configs; never pooled. Selection by ACC only.')
    write_json_atomic(out, summ)
    print(json.dumps(dict(status='complete', cells=len(cells), best_polar=best['polar']['ACC'],
                          best_ls=best['ls']['ACC'], margin=summ['best_cell_margin_ACC'],
                          fixed_pairs=fixed_stats, extended_pairs=ext_stats)), flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--indir', default=CELLS_DIR)
    ap.add_argument('--mat', default=None, help='override data/CCV.mat')
    ap.add_argument('--arm', choices=ARMS)
    ap.add_argument('--mult', type=float)
    ap.add_argument('--lam', type=float)
    ap.add_argument('--iters', type=int)
    ap.add_argument('--init', choices=INITS)
    ap.add_argument('--manifest', action='store_true')
    ap.add_argument('--summarize', action='store_true')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    os.makedirs(a.indir, exist_ok=True)
    if a.manifest:
        return write_manifest(a.indir) or 0
    if a.summarize:
        return summarize(a.indir, a.out or os.path.join(a.indir, 'summary.json'))
    if not (a.arm and a.mult is not None and a.lam is not None and a.iters and a.init):
        sys.exit('one cell requires --arm --mult --lam --iters --init')
    return run_cell(a)


if __name__ == '__main__':
    sys.exit(main())
