# -*- coding: utf-8 -*-
"""Strict aggregator for the CCV replacement evidence: no silent downgrade, no non-ACC selection, no unit mixing.

FROZEN RULES
- Selection by ACC only; NMI/Purity/ARI are evaluation only (never used to pick a cell/config/variant).
- MATLAB TSV values are raw fractions in [0,1]: they are validated and converted x100 exactly once (as the old
  generator did, `_gen_rows2.py`); ARI is absent for the MATLAB baselines and stays missing with a stated reason.
- The main-column required set is {Ours, SMVSC, LMVSC, UDBGL, FastMICE, SVD}. Any missing/NaN/wrong-dataset/duplicate/
  short-candidate column is a hard error (exit 2), never a "compare on what exists" table.
- Old-table sensitivity uses the FOUR published methods as the "strongest baseline" reference (SMVSC, LMVSC, UDBGL,
  FastMICE), because `_paper_v1.tex:279` does; a five-column strongest (adding SVD) is computed separately and labelled.
- Ties are counted separately (`n_tie`), never as losses; before/after use the same display-precision (2 dp) rule.
- The seven original datasets stay visible next to the CCV candidate; coco is moved to an explicit archived block,
  not deleted; disclosure is not chosen by the direction of the result.
- Pairing: `pair_fixed` = the five unique m/k=1 keys of the original paired set (seven dataset-configs, occurrences not
  independent); `pair_extended` = all 36 configs. The two are never pooled.

INPUTS (produced by the CCV baseline runs; the raw run material is not redistributed here): a grid summary from
`metrics/ccv_grid.py --summarize`, a baselines JSON, and a local directory holding `ccv_lmvsc.tsv` (42 rows),
`ccv_udbgl.tsv` (18 rows), `ccv_fastmice.tsv` (1 row).
"""
import argparse
import json
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from metrics import table_nmi_ari_report as T  # noqa: E402

FROZEN_FIXED = ((1.0, 10.0, 50, 'rand'), (1.0, 100.0, 50, 'rand'), (1.0, 1000.0, 50, 'eye'),
                (1.0, 1000.0, 15, 'eye'), (1.0, 100.0, 15, 'eye'))
PUBLISHED = ('SMVSC', 'LMVSC', 'UDBGL', 'FastMICE')
MAIN_MAP = {'SMVSC': 'SMVSC', 'LMVSC': 'LMVSC', 'UDBGL': 'UDBGL', 'FastMICE': 'FastMICE', 'SVD': 'SVD-KM'}
TABLE_METHODS = ('SMVSC', 'LMVSC', 'UDBGL', 'FastMICE', 'SVD')

# Current manuscript Table I / Table II (display values, 2 dp), used only for the BEFORE side.
OLD_TABLE_I = {
    'iaprtc12':   dict(Ours=49.01, SMVSC=40.97, LMVSC=44.52, UDBGL=38.91, FastMICE=44.47, SVD=44.20),
    'flickr':     dict(Ours=58.65, SMVSC=53.16, LMVSC=48.98, UDBGL=51.51, FastMICE=51.35, SVD=49.35),
    'YTF10':      dict(Ours=87.80, SMVSC=75.59, LMVSC=76.83, UDBGL=59.38, FastMICE=75.73, SVD=70.64),
    'YTF20':      dict(Ours=77.59, SMVSC=75.13, LMVSC=70.93, UDBGL=68.99, FastMICE=66.10, SVD=72.25),
    'NUSWIDEOBJ': dict(Ours=15.76, SMVSC=20.60, LMVSC=13.17, UDBGL=13.39, FastMICE=14.56, SVD=12.47),
    'animals':    dict(Ours=64.15, SMVSC=55.68, LMVSC=30.06, UDBGL=65.48, FastMICE=67.24, SVD=63.65),
    'coco':       dict(Ours=64.13, SMVSC=64.95, LMVSC=53.97, UDBGL=56.69, FastMICE=60.35, SVD=62.51),
}
OLD_TABLE_II = {'iaprtc12': (49.01, 44.32), 'flickr': (58.65, 53.31), 'YTF10': (87.80, 80.28),
                'YTF20': (77.59, 74.54), 'NUSWIDEOBJ': (15.76, 13.68), 'animals': (64.15, 63.38),
                'coco': (64.13, 64.89)}
OLD_SET = list(OLD_TABLE_I)
NEW_SET = [d for d in OLD_SET if d != 'coco'] + ['CCV']
M2_SPEC = {'lmvsc': ('lmvsc', 42, 2), 'udbgl': ('udbgl', 18, 3), 'fastmice': ('fastmice', 1, 0)}
LMVSC_ANCHORS = (10, 20, 40, 80, 160, 320)
LMVSC_ALPHAS = (0.01, 1, 100, 1000, 10000, 100000, 1000000)
UDBGL_RHOS = (0.1, 0.01, 0.0001)
UDBGL_GAMMAS = (1e-5, 1e-4, 1e-6)
FROZEN_M2_KEYS = {
    'lmvsc': {(a, al) for a in LMVSC_ANCHORS for al in LMVSC_ALPHAS},
    'udbgl': {(mm * 20, rho, g) for mm in (1, 2) for rho in UDBGL_RHOS for g in UDBGL_GAMMAS},
    'fastmice': {()},
}


def _finite(x):
    return isinstance(x, (int, float)) and math.isfinite(float(x))


def _need(cond, msg):
    if not cond:
        sys.exit('REPORT REFUSED: %s' % msg)


def parse_m2_tsv(path, kind):
    """Strict parse; returns best-by-ACC record with raw fraction and x100 display values, config and row retained."""
    _kind, expected_rows, n_cfg = M2_SPEC[kind]
    _need(os.path.exists(path), 'missing m2 TSV %s' % path)
    rows = []
    seen = set()
    for line in open(path, encoding='utf-8', errors='replace'):
        f = line.rstrip('\n').split('\t')
        if len(f) < 4:
            continue
        _need(f[0] == 'CCV', 'wrong dataset in %s: %r' % (path, f[0]))
        try:
            if kind == 'lmvsc':
                cfg = (int(f[1]), float(f[2])); acc, nmi, pur = float(f[3]), float(f[4]), float(f[5])
            elif kind == 'udbgl':
                cfg = (int(f[1]), float(f[2]), float(f[3])); acc, nmi, pur = float(f[4]), float(f[5]), float(f[6])
            else:
                cfg = (); acc, nmi, pur = float(f[1]), float(f[2]), float(f[3])
        except (ValueError, IndexError):
            sys.exit('malformed row in %s: %r' % (path, f))
        for name, v in (('ACC', acc), ('NMI', nmi), ('Purity', pur)):
            _need(math.isfinite(v) and 0.0 <= v <= 1.0, '%s %s out of [0,1] in %s: %r' % (kind, name, path, v))
        _need(cfg not in seen, 'duplicate config %r in %s' % (cfg, path))
        seen.add(cfg)
        rows.append(dict(config=cfg, ACC_raw=acc, NMI_raw=nmi, Purity_raw=pur,
                         ACC=round(100.0 * acc, 2), NMI=round(100.0 * nmi, 2), Purity=round(100.0 * pur, 2)))
    _need(len(rows) == expected_rows, '%s expected %d rows, got %d in %s' % (kind, expected_rows, len(rows), path))
    _need(len(seen) == expected_rows, '%s duplicate configs in %s' % (kind, path))
    _need(seen == FROZEN_M2_KEYS[kind],
          '%s candidate key set differs from the frozen declared set (%d vs %d) in %s'
          % (kind, len(seen), len(FROZEN_M2_KEYS[kind]), path))
    top = max(r['ACC_raw'] for r in rows)
    tied = [r for r in rows if r['ACC_raw'] == top]
    tied.sort(key=lambda r: str(r['config']))
    best = tied[0]
    selection = 'ACC_raw'
    if len(tied) > 1:
        selection = 'ACC_raw; exact tie (%d rows) broken deterministically by config key' % len(tied)
    return dict(path=path, kind=kind, n_rows=len(rows), n_unique=len(seen), best=best,
                tie_keys=[r['config'] for r in tied] if len(tied) > 1 else [],
                selection=selection, candidate_keys_exact=True,
                declared_candidates=expected_rows, note='single old-policy variant (raw); no raw/std pick')


def old_table_with_precision(replay_dir):
    """Old seven rows where possible on ORIGINAL precision, otherwise flagged as display-only.

    Original precision: Ours/LS/SVD from the ten-ACC-matched replay JSONs; LMVSC/UDBGL/FastMICE from the original
    TSV ACC-winning rows (6-decimal raw fractions x100). Display-only: old SMVSC values exist only as the printed
    2-dp table (per-cell files store the ten ACCs, not the printed mean); YTF20 additionally has a separate MATLAB
    route. The precision is recorded per cell; this is MIXED precision and is never described as "all unrounded".
    """
    rep = T.replay(replay_dir)

    def tsv_rows(name):
        p = os.path.join(os.path.dirname(os.path.abspath(T.__file__)), '_mltsv', name)
        return [l.rstrip('\n').split('\t') for l in open(p, encoding='utf-8', errors='replace') if len(l.split('\t')) >= 4]

    def raw_best(rows, acc_idx):
        best = None
        for r in rows:
            try:
                a = float(r[acc_idx])
            except ValueError:
                continue
            if math.isfinite(a) and (best is None or a > best[0]):
                best = (a, r)
        _need(best is not None, 'no finite ACC row')
        return best

    lm = tsv_rows('lmvsc_fixed.tsv'); lm_s = tsv_rows('lmvsc_supp.tsv'); lm2 = tsv_rows('lmvsc_fixed2.tsv')
    ud = tsv_rows('udbgl.tsv'); ud2 = tsv_rows('udbgl2.tsv')
    fm = tsv_rows('fastmice.tsv'); fm3 = tsv_rows('fastmice_coco3.tsv')
    floor = {}
    fp = os.path.join(os.path.dirname(os.path.abspath(T.__file__)), '_floor_both.json')
    if os.path.exists(fp):
        floor = json.load(open(fp, encoding='utf-8'))
    out, prec = {}, {}
    for ds in OLD_SET:
        out[ds], prec[ds] = {}, {}
        for col, arm in (('Ours', 'polar'), ('LS', 'ls')):
            c = rep.get((ds, 'resid', arm))
            if c and c.get('status') == 'replayed_acc_matched':
                out[ds][col] = c['metrics']['ACC']
                prec[ds][col] = 'original (replay JSON, ten-ACC matched)'
            else:
                out[ds][col] = OLD_TABLE_I[ds][col]
                prec[ds][col] = 'display 2dp'
        c = rep.get((ds, 'svd', 'svd'))
        if c and c.get('status') == 'replayed_acc_matched':
            out[ds]['SVD'] = c['metrics']['ACC']
            prec[ds]['SVD'] = 'original (replay JSON, ten-ACC matched)'
        elif c and c.get('stored_variants', {}).get('rownorm') is not None:
            out[ds]['SVD'] = float(c['stored_variants']['rownorm'])  # stored in percent
            prec[ds]['SVD'] = 'original (replay JSON stored_variants.rownorm, percent)'
        elif ds in floor:
            out[ds]['SVD'] = float(floor[ds]['arms']['SVD-KM']['variants']['rownorm'])
            prec[ds]['SVD'] = 'original (floor_both.json variants.rownorm mean, stored in percent)'
        else:
            out[ds]['SVD'] = OLD_TABLE_I[ds]['SVD']
            prec[ds]['SVD'] = 'display 2dp (replay mean_only)'
        if ds == 'coco':
            cand_lm, cand_ud, cand_fm = [r for r in lm2 if r[0] == ds], [r for r in ud2 if r[0] == ds], \
                [r for r in fm3 if r[0] == ds]
        else:
            cand_lm = [r for r in lm if r[0] == ds]
            if ds in ('flickr', 'iaprtc12'):
                cand_lm += [r for r in lm_s if r[0] == ds]
            cand_ud = [r for r in ud if r[0] == ds]
            cand_fm = [r for r in fm if r[0] == ds]
        out[ds]['LMVSC'] = 100.0 * raw_best(cand_lm, 3)[0]
        out[ds]['UDBGL'] = 100.0 * raw_best(cand_ud, 4)[0]
        out[ds]['FastMICE'] = 100.0 * raw_best(cand_fm, 1)[0]
        for meth in ('LMVSC', 'UDBGL', 'FastMICE'):
            prec[ds][meth] = 'original (TSV raw fraction x100, ACC-winning row, unrounded)'
        out[ds]['SMVSC'] = OLD_TABLE_I[ds]['SMVSC']
        prec[ds]['SMVSC'] = 'display 2dp in this report (旧稿多格存有完整 ACC，本次未重取)'
    return out, prec


def build_report(grid_summary_path, baselines_path, m2dir, replay_dir=None):
    gs = json.load(open(grid_summary_path, encoding='utf-8'))
    base = json.load(open(baselines_path, encoding='utf-8'))
    _need(gs.get('status') == 'complete', 'grid summary not complete')
    _need(gs.get('expected_cells') == 72 and gs.get('present_cells') == 72, 'grid coverage != 72')
    _need(tuple(tuple(x) for x in
                [(c['mult'], c['lam'], c['iters'], c['init']) for c in gs['pair_fixed']['configs']]) == FROZEN_FIXED,
          'pair_fixed configs differ from the frozen five')
    _need(gs['pair_fixed']['stats']['n'] == 5, 'pair_fixed n != 5')
    _need(gs['pair_extended']['stats']['n'] == 36, 'pair_extended n != 36')
    for arm in ('polar', 'ls'):
        b = gs['best_by_ACC'][arm]
        for k in ('ACC', 'NMI', 'Purity', 'ARI_pct'):
            _need(_finite(b[k]), 'grid best %s.%s not finite' % (arm, k))
    mt = base.get('main_table') or {}
    for need_key in ('SMVSC', 'SVD-KM', 'BSV', 'Concat', 'PCA'):
        _need(need_key in mt, 'baselines main_table missing %s' % need_key)
        for k in ('ACC', 'NMI', 'Purity', 'ARI_pct'):
            _need(_finite(mt[need_key].get(k)), 'main_table %s.%s not finite' % (need_key, k))
    _need('smvsc_module' in base and base['smvsc_module'].get('weighted_z') is False, 'smvsc module not verified')
    m2 = {kind: parse_m2_tsv(os.path.join(m2dir, 'ccv_%s.tsv' % kind), kind) for kind in M2_SPEC}
    # CCV main numeric values: selection already made by ACC; NMI/Purity/ARI read from the SAME winning cells/rows
    ccv = dict(ACC={}, NMI={}, Purity={}, ARI={}, source={})
    def put(method, acc, nmi, pur, ari, src):
        for name, v in (('ACC', acc), ('NMI', nmi), ('Purity', pur)):
            ccv[name][method] = round(float(v), 2)
        if ari is not None:
            ccv['ARI'][method] = round(float(ari), 2)
        ccv['source'][method] = src
    p, l = gs['best_by_ACC']['polar'], gs['best_by_ACC']['ls']
    put('Ours', p['ACC'], p['NMI'], p['Purity'], p['ARI_pct'],
        'grid polar best-by-ACC config=%s' % p['config'])
    put('LS', l['ACC'], l['NMI'], l['Purity'], l['ARI_pct'], 'grid ls best-by-ACC config=%s' % l['config'])
    for col in ('SMVSC', 'SVD', 'BSV', 'Concat', 'PCA'):
        r = mt[MAIN_MAP.get(col, col)]
        put(col, r['ACC'], r['NMI'], r['Purity'], r.get('ARI_pct'),
            'ccv_baselines.py main_table (%s)' % ('SMVSC-code' if col == 'SMVSC' else 'rownorm'))
    for col, kind in (('LMVSC', 'lmvsc'), ('UDBGL', 'udbgl'), ('FastMICE', 'fastmice')):
        b = m2[kind]['best']
        put(col, b['ACC'], b['NMI'], b['Purity'], None,
            'm2 MATLAB %s; variant=raw; config=%s; candidates_scored=%d' % (kind, b['config'], m2[kind]['n_rows']))
    for col in ('Ours', 'SMVSC', 'LMVSC', 'UDBGL', 'FastMICE', 'SVD'):
        _need(col in ccv['ACC'], 'CCV main column missing: %s' % col)
    # full-precision CCV values for the replacement statistics (md still displays 2dp)
    ccv_raw = {}
    for col in ('Ours', 'LS', 'SMVSC', 'SVD', 'BSV', 'Concat', 'PCA'):
        if col in ('Ours', 'LS'):
            b = gs['best_by_ACC']['polar' if col == 'Ours' else 'ls']
            ccv_raw[col] = b['ACC']
        elif col == 'SMVSC':
            ccv_raw[col] = mt['SMVSC']['ACC']
        elif col == 'SVD':
            ccv_raw[col] = mt['SVD-KM']['ACC']
        else:
            ccv_raw[col] = mt[col]['ACC']
    for col, kind in (('LMVSC', 'lmvsc'), ('UDBGL', 'udbgl'), ('FastMICE', 'fastmice')):
        ccv_raw[col] = 100.0 * m2[kind]['best']['ACC_raw']
    old_tbl, prec = old_table_with_precision(replay_dir) if replay_dir else (
        {d: dict(OLD_TABLE_I[d]) for d in OLD_SET},
        {d: {m: 'display 2dp' for m in ('Ours', 'LS') + TABLE_METHODS} for d in OLD_SET})
    ccv_row = {m: ccv_raw[m] for m in TABLE_METHODS}
    ccv_row['Ours'] = ccv_raw['Ours']
    new_table = {ds: dict(old_tbl[ds]) for ds in NEW_SET if ds != 'CCV'}
    new_table['CCV'] = ccv_row
    keep = [d for d in NEW_SET if d in new_table]
    # aggregate validation: every dataset must have Ours + all four published baselines + SVD for the table
    for ds in keep:
        row = new_table[ds]
        for m in ('Ours',) + TABLE_METHODS:
            _need(_finite(row.get(m)), 'replacement table missing %s/%s' % (ds, m))

    def margins(table, ds_list, methods):
        out = {}
        for m in methods:
            diffs = [table[ds]['Ours'] - table[ds][m] for ds in ds_list]
            out[m] = dict(n=len(diffs), ahead=sum(1 for x in diffs if x > 1e-12),
                          behind=sum(1 for x in diffs if x < -1e-12),
                          n_tie=sum(1 for x in diffs if abs(x) <= 1e-12),
                          mean=round(st.mean(diffs), 2), median=round(st.median(diffs), 2))
        return out

    def strongest(table, ds_list, methods):
        rows = []
        for ds in ds_list:
            vals = [(table[ds][m], m) for m in methods]
            best_v, best_m = max(vals)
            diff = table[ds]['Ours'] - best_v
            rows.append(dict(ds=ds, method=best_m, best=best_v, ours=table[ds]['Ours'], diff_raw=diff,
                             margin=round(diff, 2)))
        diffs = [r['diff_raw'] for r in rows]
        return dict(rows=rows, ahead=sum(1 for x in diffs if x > 0), behind=sum(1 for x in diffs if x < 0),
                    n_tie=sum(1 for x in diffs if x == 0), mean=round(st.mean(diffs), 4))

    before_tbl = {d: old_tbl[d] for d in OLD_SET}
    agg_before = dict(per_method=margins(before_tbl, OLD_SET, PUBLISHED),
                      strongest4=strongest(before_tbl, OLD_SET, PUBLISHED),
                      strongest5=strongest(before_tbl, OLD_SET, PUBLISHED + ('SVD',)))
    agg_after = dict(per_method=margins(new_table, keep, PUBLISHED),
                     strongest4=strongest(new_table, keep, PUBLISHED),
                     strongest5=strongest(new_table, keep, PUBLISHED + ('SVD',)))
    ccv_pub = [(ccv_raw[m], m) for m in PUBLISHED]
    ccv_best_pub = max(ccv_pub)
    ccv_strongest_statement = dict(
        published_method=ccv_best_pub[1], published_ACC=round(ccv_best_pub[0], 2),
        ours_minus_published=round(ccv_raw['Ours'] - ccv_best_pub[0], 2),
        svd_ACC=round(ccv_raw['SVD'], 2), ours_minus_svd=round(ccv_raw['Ours'] - ccv_raw['SVD'], 2),
        note='CCV: strongest published baseline is %s; SVD-KM is stronger than Ours on CCV.' % ccv_best_pub[1])
    printed_diffs = {}
    if replay_dir:
            for ds in OLD_SET:
                printed_diffs[ds] = {}
                for m in ('Ours', 'LS', 'SMVSC', 'LMVSC', 'UDBGL', 'FastMICE', 'SVD'):
                    want = (OLD_TABLE_II[ds][0] if m == 'Ours' else OLD_TABLE_II[ds][1] if m == 'LS'
                            else OLD_TABLE_I[ds][m])
                    got = old_tbl[ds][m]
                    printed_diffs[ds][m] = round(got - want, 6)
                    _need(abs(got - want) <= 0.0051, 'ACC key mismatch vs printed %s/%s: %.6f vs %.6f'
                          % (ds, m, got, want))
    abl_old = {ds: round(OLD_TABLE_II[ds][0] - OLD_TABLE_II[ds][1], 2) for ds in OLD_SET}
    abl_new = {ds: v for ds, v in abl_old.items() if ds != 'coco'}
    abl_new['CCV'] = round(round(ccv_raw['Ours'], 2) - round(ccv_raw['LS'], 2), 2)  # printed-ACC protocol
    abl_ccv_unrounded = round(ccv_raw['Ours'] - ccv_raw['LS'], 4)
    def abl(d):
        v = list(d.values())
        return dict(n=len(v), mean=round(st.mean(v), 2), median=round(st.median(v), 2),
                    n_pos=sum(1 for x in v if x > 0), n_neg=sum(1 for x in v if x < 0),
                    n_tie=sum(1 for x in v if x == 0))
    report = dict(
        frozen=dict(dataset='CCV', identity=dict(n=6773, V=3, dims=[20, 20, 20], k=20),
                    feasible_m=[20], declared_multiples=[0.5, 1, 1.5, 2, 3, 5, 8, 12, 16],
                    lambdas=[1e-3, 1e-2, 1e-1, 1, 10, 100, 1e3, 1e4, 1e6], iters=[15, 50],
                    inits=['eye', 'rand'], candidates_per_arm=36, cells=72,
                    selection_metric='ACC', evaluation_metrics=['NMI', 'Purity', 'ARI_pct'],
                    preprocessing='mapstd_rows_to_cols per view, no shuffle',
                    readout='row-normalised embedding, ten k-means seeds 0..9, n_init=10',
                    old_baseline_variant_policy='single old-policy variant per method (raw); NOT raw/std pick'),
        ccv_cells=ccv,
        ccv_missing=dict(matlab_ari='MATLAB baselines never stored ARI; per-seed labels absent; left missing, not '
                                    'recomputed. Python rows do carry ARI.'),
        m2=dict(methods={k: dict(path=v['path'], n_rows=v['n_rows'], n_unique=v['n_unique'],
                                 declared_candidates=v['declared_candidates'],
                                 candidate_keys_exact=v['candidate_keys_exact'],
                                 best_config=v['best']['config'], best_ACC_raw=v['best']['ACC_raw'],
                                 best_ACC_display=v['best']['ACC'], selection=v['selection'],
                                 tie_keys=v['tie_keys'], note=v['note'])
                         for k, v in m2.items()}),
        replacement_table=new_table, archived_coco=OLD_TABLE_I['coco'],
        precision=dict(
            note='MIXED precision, not "all unrounded": old Ours/LS/SVD come from the replay JSONs (original precision), '
                 'old LMVSC/UDBGL/FastMICE from original TSV ACC-winning rows (original precision), old SMVSC only from '
                 'the printed 2-dp table (display-only); CCV values are from the run JSONs (original precision). '
                 'Aggregates are recomputed on these values, not on re-rounded 2-dp numbers.',
            old=prec,
            ccv={m: 'original (run JSON)' for m in ('Ours', 'LS', 'SMVSC', 'LMVSC', 'UDBGL', 'FastMICE', 'SVD',
                                                    'BSV', 'Concat', 'PCA')}),
        ccv_strongest_published=ccv_strongest_statement,
        printed_vs_stored=printed_diffs,
        ablation_precision=dict(printed_protocol='old Table II: round each ACC to 2dp, then subtract; CCV addition uses the same printed protocol', ccv_unrounded=abl_ccv_unrounded, note='the raw-difference value is shown only as a check, not mixed into the printed table'),
        aggregates_before_7=agg_before, aggregates_after_6_plus_ccv=agg_after,
        ablation_before_7=dict(values=abl_old, stats=abl(abl_old)),
        ablation_after_6_plus_ccv=dict(values=abl_new, stats=abl(abl_new)),
        pairing=dict(fixed=gs['pair_fixed'], extended=gs['pair_extended'],
                     note='fixed = five unique m/k=1 keys of the original paired set (seven dataset-configs); '
                          'extended = all 36 configs; never pooled'),
        reuse_audit=[dict(source='old host-local CCV run cache (not shipped)', used=False,
                          reason='shuffle_seed=0 + 15 iters, different protocol; not read'),
                     dict(source='replayed seven-dataset run JSONs (not shipped)', used='separate deliverable',
                          reason='NMI/Purity/ARI replay for the seven old datasets')],
    )
    return report


def render_md(rep):
    md = ['# CCV 替换实验：证据表与敏感性（自动生成，仅聚合已审阅运行）', '',
          '选择规则：**只按 ACC 选格/选 variant**；NMI/Purity/ARI 为评价列，不参与任何排序。配对 fixed/extended 分开，不合并。', '',
          '## 1. CCV 单方法数值（ACC-best 格/行；同格读出其余指标）', '',
          '| 方法 | ACC | NMI | Purity | ARI(×100) | 来源 |', '|---|---:|---:|---:|---:|---|']
    ccv = rep['ccv_cells']
    for m in ('Ours', 'LS', 'SMVSC', 'LMVSC', 'UDBGL', 'FastMICE', 'SVD', 'BSV', 'Concat', 'PCA'):
        if m in ccv['ACC']:
            md.append('| %s | %.2f | %s | %s | %s | %s |' % (
                m, ccv['ACC'][m],
                ('%.2f' % ccv['NMI'][m]) if m in ccv['NMI'] else '缺',
                ('%.2f' % ccv['Purity'][m]) if m in ccv['Purity'] else '缺',
                ('%.2f' % ccv['ARI'][m]) if m in ccv['ARI'] else '缺（原因见 §5）',
                ccv['source'].get(m, '')))
    md += ['', '## 2. 替换后主表（6 旧 + CCV；coco 归档保留，不删除）', '',
           '| 数据 | Ours | SMVSC | LMVSC | UDBGL | FastMICE | SVD |', '|---|---:|---:|---:|---:|---:|---:|']
    for ds, r in rep['replacement_table'].items():
        md.append('| %s | ' % ds + ' | '.join('%.2f' % r[m] for m in ('Ours',) + TABLE_METHODS) + ' |')
    md += ['', '## 3. 替换前后敏感性（统计用原始精度；**混合精度**，见下；tie 单列）', '',
           '- CCV 上最强已发表基线 = **%s（%.2f）**，Ours−最强发表 = **%+.2f**；SVD=%.2f，Ours−SVD = **%+.2f**。' % (
               rep['ccv_strongest_published']['published_method'],
               rep['ccv_strongest_published']['published_ACC'],
               rep['ccv_strongest_published']['ours_minus_published'],
               rep['ccv_strongest_published']['svd_ACC'],
               rep['ccv_strongest_published']['ours_minus_svd']),
           '- **精度说明**：' + rep['precision']['note']]
    for name, agg in (('before: 7 集（含 coco）', rep['aggregates_before_7']),
                      ('after: 6 旧 + CCV', rep['aggregates_after_6_plus_ccv'])):
        s4, s5 = agg['strongest4'], agg['strongest5']
        md.append('- **%s**：四发表基线参照 ahead/behind/tie = %d/%d/%d，mean=%s；五列参照（含 SVD）'
                  ' ahead/behind/tie = %d/%d/%d，mean=%s' % (
                      name, s4['ahead'], s4['behind'], s4['n_tie'], s4['mean'],
                      s5['ahead'], s5['behind'], s5['n_tie'], s5['mean']))
    md += ['', '- 消融 Ours−LS：before %s；after %s' % (
        json.dumps(rep['ablation_before_7']['stats'], ensure_ascii=False),
        json.dumps(rep['ablation_after_6_plus_ccv']['stats'], ensure_ascii=False)),
        '- 消融口径：旧七集与 CCV 均按**印刷协议**（各 ACC 先 2dp 再相减）；CCV 未舍入差 = %s（仅核对用，不混入表）。' % rep['ablation_precision']['ccv_unrounded'],
        '', '## 4. 配对（fixed 与 extended 分开）', '']
    pf, pe = rep['pairing']['fixed'], rep['pairing']['extended']
    for tag, blk in (('fixed（原配对中 m/k=1 的唯一配置 5 个；7 个 dataset-config 去重）', pf),
                     ('extended（全部 36 个可行配置）', pe)):
        s = blk['stats']
        md.append('- **%s**：n=%d，diff 均值 %.2f、median %.2f、正/负/平 %d/%d/%d' % (
            tag, s['n'], s['mean'], s['median'], s['n_pos'], s['n_neg'], s['n_tie']))
    md += ['', '## 5. 缺失/不可行/复用审计', '',
           '- 不可行：m/k=0.5（m<k）与 m/k>1（m>min d_v=20）全部在 manifest 中记录，未运行。',
           '- MATLAB 基线（LMVSC/UDBGL/FastMICE）无 ARI：原始实现只回 ACC/NMI/Purity 且无逐 seed 标签，留缺不补。',
           '- 旧 CCV 结果（shuffle_seed=0 + 15 iters）未使用；七旧集 NMI/ARI 见 the NMI/ARI companion table。',
           '', '## 6. m2 基线政策与候选数', '',
           '- 旧政策为单来源（raw），非 raw/std 择优；本轮 CCV 同政策：LMVSC 42、UDBGL 18 声明候选，FastMICE 1 条记录（5 次运行）。']
    return '\n'.join(md) + '\n'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--grid-summary', required=True)
    ap.add_argument('--baselines', required=True)
    ap.add_argument('--m2dir', required=True)
    ap.add_argument('--replay-dir', default=None,
                    help='replay run dir (resid_*.json/svd_*.json) for original-precision old Ours/LS/SVD')
    ap.add_argument('--out-json', default='ccv_evidence.json')
    ap.add_argument('--out-md', default='CCV_RESULT.md')
    a = ap.parse_args()
    rep = build_report(a.grid_summary, a.baselines, a.m2dir, a.replay_dir)
    os.makedirs(os.path.dirname(a.out_json) or '.', exist_ok=True)
    json.dump(rep, open(a.out_json, 'w', encoding='utf-8'), indent=1)
    open(a.out_md, 'w', encoding='utf-8').write(render_md(rep))
    print(json.dumps(dict(status='ok', out=a.out_json, md=a.out_md, ccv_acc=rep['ccv_cells']['ACC'])), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
