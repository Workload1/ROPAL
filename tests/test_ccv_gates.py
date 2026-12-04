# -*- coding: utf-8 -*-
"""No-fit regression for the CCV gate/summary/report logic (synthetic data only; no dataset, no remote, no fitting).

Run: python tests/test_ccv_gates.py  (from the repository root; no dataset, network or fitting needed)
Covers the reviewer's minimal cases: synthetic 72 cells and ten readouts through the REAL summary; five/36 pair keys;
selection strictly by ACC (higher-NMI decoy must not win); MATLAB 0.566907 -> 56.69; old seven-row strongest reference
uses the four published methods; injected missing/extra key, wrong ds, NaN, short/duplicate m2 rows, missing SVD column
and ties -> refusal / tie counted separately; launcher cell names (%g) exist-able.
"""
import json
import math
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
import metrics.ccv_grid as G  # noqa: E402
import metrics.ccv_report as R  # noqa: E402

FAILS = []


def check(name, cond):
    print('%-72s %s' % (name, 'PASS' if cond else 'FAIL'))
    if not cond:
        FAILS.append(name)


def mk_metrics(acc, nmi, pur, ari, k=20, seed=0):
    per = [dict(ACC=acc, NMI=nmi, Purity=pur, Fscore=0.0, ARI_raw=ari / 100.0, ARI_pct=ari) for _ in range(10)]
    keys = ('ACC', 'NMI', 'Purity', 'Fscore', 'ARI_raw', 'ARI_pct')
    return dict(mean={x: sum(r[x] for r in per) / 10.0 for x in keys},
                sd={x: 0.0 for x in keys}, per_seed=per)


def write_cell(root, arm, mult, lam, iters, init, met, name=None):
    fn = (name or G.cell_name(arm, mult, lam, iters, init)) + '.json'
    rec = dict(ds='CCV', arm=arm, config=dict(m_mult=mult, lam=lam, iters=iters, init=init, m=20, k=20, dmin=20),
               status='ok', metrics=met['mean'], metrics_sd=met['sd'], per_seed=met['per_seed'])
    json.dump(rec, open(os.path.join(root, fn), 'w', encoding='utf-8'))
    return fn


def make_grid(tmp):
    cells = os.path.join(tmp, 'cells')
    os.makedirs(cells)
    decoy = (1.0, 100.0, 50, 'rand')
    best = (1.0, 10.0, 50, 'rand')
    for arm in G.ARMS:
        for mu in G.MULT_FEASIBLE:
            for lam in G.LAMBDAS:
                for t in G.ITERS:
                    for ini in G.INITS:
                        key = (arm, mu, lam, t, ini)
                        if key == ('polar',) + decoy:
                            met = mk_metrics(31.0, 5.0, 50.0, 1.0)      # highest ACC, low NMI
                        elif key == ('polar',) + best:
                            met = mk_metrics(30.0, 99.0, 50.0, 2.0)      # higher NMI must NOT be selected
                        elif arm == 'polar':
                            met = mk_metrics(20.0, 10.0, 40.0, 1.0)
                        else:
                            met = mk_metrics(25.0, 8.0, 35.0, 1.0) if key == ('ls',) + best else mk_metrics(10.0, 5.0, 20.0, 1.0)
                        write_cell(cells, *key, met)
    return cells


def make_baselines(tmp):
    mt = {}
    for col in ('SMVSC', 'SVD-KM', 'BSV', 'Concat', 'PCA'):
        mt[col] = dict(ACC=40.0, NMI=45.0, Purity=50.0, ARI_pct=10.0)
    rec = dict(dataset='CCV', smvsc_module=dict(path='/x/smvsc.py', signature='(Xs,d,m,weighted_z=True)',
                                                weighted_z=False),
               main_table=mt, floors={}, SMVSC={})
    p = os.path.join(tmp, 'baselines.json')
    json.dump(rec, open(p, 'w', encoding='utf-8'))
    return p


def make_m2(tmp):
    d = os.path.join(tmp, 'm2')
    os.makedirs(d)
    lm = os.path.join(d, 'ccv_lmvsc.tsv')
    rows = []
    for a in (10, 20, 40, 80, 160, 320):
        for al in (0.01, 1, 100, 1000, 10000, 100000, 1000000):
            acc = 0.566907 if (a == 320 and al == 1000000) else 0.40 + (a % 7) * 0.001
            nmi = 0.70 if (a == 320 and al == 1000000) else 0.30
            rows.append('CCV\t%d\t%g\t%r\t%r\t%r\t1.0' % (a, al, acc, nmi, 0.5))
    open(lm, 'w', encoding='utf-8').write('\n'.join(rows) + '\n')
    ud = os.path.join(d, 'ccv_udbgl.tsv')
    rows = []
    i = 0
    for mm in (1, 2):
        for rho in (0.1, 0.01, 0.0001):
            for g in (1e-5, 1e-4, 1e-6):
                rows.append('CCV\t%d\t%g\t%g\t0.45\t0.6\t0.5\t1.0' % (mm * 20, rho, g))
                i += 1
    open(ud, 'w', encoding='utf-8').write('\n'.join(rows) + '\n')
    fm = os.path.join(d, 'ccv_fastmice.tsv')
    open(fm, 'w', encoding='utf-8').write('CCV\t0.60\t0.71\t0.68\t0.0\t1.0\n')
    return d


def expect_exit(fn, name):
    try:
        fn()
    except SystemExit:
        check(name, True)
        return
    check(name, False)


def main():
    tmp = tempfile.mkdtemp(prefix='ccv_gate_')
    try:
        cells = make_grid(tmp)
        summ_path = os.path.join(tmp, 'summary.json')
        G.summarize(cells, summ_path)
        s = json.load(open(summ_path, encoding='utf-8'))
        check('summary 72/72 complete', s['present_cells'] == 72 and s['expected_cells'] == 72)
        check('pair_fixed n=5 and configs match frozen five',
              s['pair_fixed']['stats']['n'] == 5 and tuple(tuple(x) for x in
              [(c['mult'], c['lam'], c['iters'], c['init']) for c in s['pair_fixed']['configs']]) == R.FROZEN_FIXED)
        check('pair_extended n=36', s['pair_extended']['stats']['n'] == 36)
        check('selection by ACC not NMI (decoy wins)',
              s['best_by_ACC']['polar']['ACC'] == 31.0 and s['best_by_ACC']['polar']['NMI'] == 5.0)
        check('cell_name 1e6 spelling matches shell printf %g',
              G.cell_name('polar', 1.0, 1e6, 15, 'eye') == 'ccv__polar__m1__l1e+06__t15__eye')
        # injections
        shutil.copy(os.path.join(cells, G.cell_name('polar', 1.0, 10.0, 15, 'eye') + '.json'),
                    os.path.join(cells, G.cell_name('polar', 1.0, 2.0, 15, 'eye') + '.json'))
        expect_exit(lambda: G.summarize(cells, summ_path), 'extra key -> refused')
        os.remove(os.path.join(cells, G.cell_name('polar', 1.0, 2.0, 15, 'eye') + '.json'))
        victim = os.path.join(cells, G.cell_name('ls', 1.0, 10.0, 15, 'eye') + '.json')
        data = json.load(open(victim, encoding='utf-8'))
        data['metrics']['NMI'] = float('nan')
        json.dump(data, open(victim, 'w', encoding='utf-8'))
        expect_exit(lambda: G.summarize(cells, summ_path), 'NaN metric -> refused')
        os.remove(victim)
        expect_exit(lambda: G.summarize(cells, summ_path), 'missing cell -> refused')
        write_cell(cells, 'ls', 1.0, 10.0, 15, 'eye', mk_metrics(10.0, 5.0, 20.0, 1.0))
        # report on synthetic data
        bpath = make_baselines(tmp)
        m2 = make_m2(tmp)
        rep = R.build_report(summ_path, bpath, m2)
        check('MATLAB fraction 0.566907 -> display 56.69', rep['m2']['methods']['lmvsc']['best_ACC_display'] == 56.69)
        check('LMVSC selected by ACC (56.69) not NMI',
              rep['ccv_cells']['ACC']['LMVSC'] == 56.69)
        check('CCV main columns all present',
              all(c in rep['ccv_cells']['ACC'] for c in ('Ours', 'SMVSC', 'LMVSC', 'UDBGL', 'FastMICE', 'SVD')))
        check('four-published strongest excludes SVD', all(m in R.PUBLISHED for m in
              [r['method'] for r in rep['aggregates_before_7']['strongest4']['rows']]))
        check('render_md works', len(R.render_md(rep)) > 500)
        # two counterexamples for the m2 selection: display-equal ACC, and an exact raw tie
        def write_lm(path, override):
            lines = []
            for a in (10, 20, 40, 80, 160, 320):
                for al in (0.01, 1, 100, 1000, 10000, 100000, 1000000):
                    acc = override.get((a, al), 0.40)
                    lines.append('CCV\t%d\t%g\t%.6f\t0.30\t0.50\t1.0' % (a, al, acc))
            open(path, 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
        tiecmp = os.path.join(tmp, 'ccv_lmvsc_tiecmp.tsv')
        write_lm(tiecmp, {(10, 0.01): 0.50001, (20, 0.01): 0.50004})
        p = R.parse_m2_tsv(tiecmp, 'lmvsc')
        check('m2 winner selected by ACC_raw, not rounded display (0.50004 wins)',
              p['best']['config'] == (20, 0.01) and p['best']['ACC'] == 50.0)
        tie = os.path.join(tmp, 'ccv_lmvsc_tie.tsv')
        write_lm(tie, {(10, 0.01): 0.50004, (20, 0.01): 0.50004})
        p = R.parse_m2_tsv(tie, 'lmvsc')
        check('exact raw tie recorded with deterministic config-key choice',
              len(p['tie_keys']) == 2 and p['best']['config'] == (10, 0.01) and 'tie' in p['selection'])
        badset = os.path.join(tmp, 'ccv_lmvsc_badset.tsv')
        write_lm(badset, {})
        lines_bad = []
        for ln in open(badset, encoding='utf-8').read().strip().split('\n'):
            if ln.startswith('CCV\t10\t'):
                ln = ln.replace('CCV\t10\t', 'CCV\t999\t', 1)
            lines_bad.append(ln)
        open(badset, 'w', encoding='utf-8').write('\n'.join(lines_bad) + '\n')
        expect_exit(lambda: R.parse_m2_tsv(badset, 'lmvsc'), 'candidate key set mismatch -> refused')
        # rejections
        bad = dict(rep)
        b2 = json.load(open(bpath, encoding='utf-8')); b2['main_table'].pop('SVD-KM')
        p2 = os.path.join(tmp, 'baselines_nosvd.json'); json.dump(b2, open(p2, 'w', encoding='utf-8'))
        expect_exit(lambda: R.build_report(summ_path, p2, m2), 'missing SVD-KM column -> refused')
        b3 = json.load(open(bpath, encoding='utf-8')); b3['smvsc_module']['weighted_z'] = True
        p3 = os.path.join(tmp, 'baselines_nosmvsc.json'); json.dump(b3, open(p3, 'w', encoding='utf-8'))
        expect_exit(lambda: R.build_report(summ_path, p3, m2), 'unverified smvsc module -> refused')
        # wrong dataset / short rows / duplicate
        lm = os.path.join(m2, 'ccv_lmvsc.tsv')
        orig = open(lm, encoding='utf-8').read()
        open(lm, 'w', encoding='utf-8').write(orig.replace('CCV\t', 'IA\t', 1))
        expect_exit(lambda: R.build_report(summ_path, bpath, m2), 'wrong dataset -> refused')
        open(lm, 'w', encoding='utf-8').write('\n'.join(orig.strip().split('\n')[:41]) + '\n')
        expect_exit(lambda: R.build_report(summ_path, bpath, m2), 'short candidate rows -> refused')
        lines = orig.strip().split('\n')
        open(lm, 'w', encoding='utf-8').write('\n'.join(lines + [lines[0]]) + '\n')
        expect_exit(lambda: R.build_report(summ_path, bpath, m2), 'duplicate config -> refused')
        open(lm, 'w', encoding='utf-8').write(orig)
        # raw-difference boundary: +0.004 must count as ahead even though the printed margin rounds to 0.00
        old_smvsc = R.OLD_TABLE_I['iaprtc12']['SMVSC']
        base_ours = R.OLD_TABLE_I['iaprtc12']['Ours']
        R.OLD_TABLE_I['iaprtc12']['SMVSC'] = base_ours - 0.004
        rb = R.build_report(summ_path, bpath, m2)
        row = [r for r in rb['aggregates_before_7']['strongest4']['rows'] if r['ds'] == 'iaprtc12'][0]
        check('raw +0.004 counts ahead (margin prints 0.00)', row['margin'] == 0.0 and row['diff_raw'] > 0
              and rb['aggregates_before_7']['strongest4']['ahead'] >= 1)
        R.OLD_TABLE_I['iaprtc12']['SMVSC'] = base_ours + 0.004
        rb2 = R.build_report(summ_path, bpath, m2)
        row2 = [r for r in rb2['aggregates_before_7']['strongest4']['rows'] if r['ds'] == 'iaprtc12'][0]
        check('raw -0.004 counts behind (margin prints 0.00)', row2['margin'] == 0.0 and row2['diff_raw'] < 0)
        R.OLD_TABLE_I['iaprtc12']['SMVSC'] = old_smvsc
        # tie handling: force one old-table cell to a tie and verify margin==0 is counted as n_tie, not behind
        old = R.OLD_TABLE_I['iaprtc12']['SMVSC']
        R.OLD_TABLE_I['iaprtc12']['SMVSC'] = R.OLD_TABLE_I['iaprtc12']['Ours']
        rep_tie = R.build_report(summ_path, bpath, m2)
        row = [r for r in rep_tie['aggregates_before_7']['strongest4']['rows'] if r['ds'] == 'iaprtc12'][0]
        check('tie counted separately (margin=0 -> n_tie, not behind)',
              row['margin'] == 0.0 and rep_tie['aggregates_before_7']['strongest4']['n_tie'] >= 1)
        R.OLD_TABLE_I['iaprtc12']['SMVSC'] = old
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print('\nSELFTEST', 'PASS' if not FAILS else 'FAIL: ' + '; '.join(FAILS))
    return 0 if not FAILS else 1


if __name__ == '__main__':
    sys.exit(main())
