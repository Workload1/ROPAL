# -*- coding: utf-8 -*-
"""Build the traceable NMI / ARI / Purity companion table for Tables I/II (seven datasets).

WHAT IT DOES
- Reads a replay run directory (`<run>/resid_*.json`, `<run>/svd_*.json`, `status.tsv`) and
  publishes metrics ONLY for cells whose status is `replayed_acc_matched`; `replayed_mean_only` (SVD YTF10/NUSWIDEOBJ)
  and failed cells are left MISSING with the recorded reason.
- Baseline NMI/Purity come from the ORIGINAL stored TSVs at the ACC-winning rows (`_mltsv/*.tsv`), i.e. the same run
  and configuration as the reported ACC; the MATLAB NMI is MI/max(H1,H2) and stays labelled as such.
- ARI: never stored by the original MATLAB runs -> missing with a reason for the MATLAB baselines; the replayed Python
  cells carry sklearn ARI (raw + x100).
- Never re-selects by NMI/ARI; all cells are the already-frozen ACC-winning cells.

DEFINITIONS
- ACC: Hungarian-matched accuracy on all n samples.
- Python NMI: sklearn `normalized_mutual_info_score` (arithmetic normalisation) x100.
- MATLAB NMI: `MutualInfo` = MI / max(H1,H2), base-2 logs, x100 -> a different definition from the Python rows.
- Purity: max correct per predicted cluster / n (both implementations agree).
- ARI: sklearn `adjusted_rand_score` (can be negative), stored raw and x100.

NOTE: this is the evidence aggregator used while preparing the paper. It reads a replay run directory
(`resid_*.json`, `svd_*.json`) and the original baseline TSVs (`_mltsv/*.tsv`) from the author's run tree;
neither the run directory nor the TSVs are redistributed here. It is included for transparency, not as a
standalone reproduction path.

USAGE: python -m metrics.table_nmi_ari_report --rundir <run> [--out-md ...] [--out-json ...]
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DS = ('iaprtc12', 'flickr', 'YTF10', 'YTF20', 'NUSWIDEOBJ', 'animals', 'coco')
METHODS = ('Ours', 'LS', 'SMVSC', 'LMVSC', 'UDBGL', 'FastMICE', 'SVD')
CURRENT = {  # Table I ACC (display), from the live manuscript
    'iaprtc12': dict(Ours=49.01, SMVSC=40.97, LMVSC=44.52, UDBGL=38.91, FastMICE=44.47, SVD=44.20, LS=44.32),
    'flickr': dict(Ours=58.65, SMVSC=53.16, LMVSC=48.98, UDBGL=51.51, FastMICE=51.35, SVD=49.35, LS=53.31),
    'YTF10': dict(Ours=87.80, SMVSC=75.59, LMVSC=76.83, UDBGL=59.38, FastMICE=75.73, SVD=70.64, LS=80.28),
    'YTF20': dict(Ours=77.59, SMVSC=75.13, LMVSC=70.93, UDBGL=68.99, FastMICE=66.10, SVD=72.25, LS=74.54),
    'NUSWIDEOBJ': dict(Ours=15.76, SMVSC=20.60, LMVSC=13.17, UDBGL=13.39, FastMICE=14.56, SVD=12.47, LS=13.68),
    'animals': dict(Ours=64.15, SMVSC=55.68, LMVSC=30.06, UDBGL=65.48, FastMICE=67.24, SVD=63.65, LS=63.38),
    'coco': dict(Ours=64.13, SMVSC=64.95, LMVSC=53.97, UDBGL=56.69, FastMICE=60.35, SVD=62.51, LS=64.89),
}


def _rows(path):
    out = []
    if not os.path.exists(path):
        return out
    for line in open(path, encoding='utf-8', errors='replace'):
        f = line.rstrip('\n').split('\t')
        if len(f) >= 4:
            out.append(f)
    return out


def _max_acc(rows, acc_idx):
    best = None
    for r in rows:
        try:
            a = float(r[acc_idx])
        except ValueError:
            continue
        if not math.isfinite(a):
            continue
        if best is None or a > best[0]:
            best = (a, r)
    if best is None:
        sys.exit('no finite ACC row for %r' % (rows[:1],))
    return best


def baselines():
    """Original TSV rows at the ACC-winning configuration, in display units (x100).

    coco MUST use only the corrected sources: lmvsc_fixed2.tsv, udbgl2.tsv, fastmice_coco3.tsv (the earlier
    fastmice.tsv coco row is NaN and must never be read). Every result is cross-checked against the manuscript ACC.
    """
    out = {}
    p = os.path.join(HERE, '_mltsv')
    lm_fixed = _rows(os.path.join(p, 'lmvsc_fixed.tsv'))
    lm_supp = _rows(os.path.join(p, 'lmvsc_supp.tsv'))
    lm_fixed2 = _rows(os.path.join(p, 'lmvsc_fixed2.tsv'))
    for ds in DS:
        if ds == 'coco':
            cand = [r for r in lm_fixed2 if r[0] == ds]
        else:
            cand = [r for r in lm_fixed if r[0] == ds]
            if ds in ('flickr', 'iaprtc12'):
                cand += [r for r in lm_supp if r[0] == ds]
        b = _max_acc(cand, 3)
        out.setdefault('LMVSC', {})[ds] = (round(float(b[1][3]) * 100, 2), round(float(b[1][4]) * 100, 2),
                                            round(float(b[1][5]) * 100, 2), b[1][1:3])
    ud = _rows(os.path.join(p, 'udbgl.tsv'))
    ud2 = _rows(os.path.join(p, 'udbgl2.tsv'))
    for ds in DS:
        cand = [r for r in (ud2 if ds == 'coco' else ud) if r[0] == ds]
        b = _max_acc(cand, 4)
        out.setdefault('UDBGL', {})[ds] = (round(float(b[1][4]) * 100, 2), round(float(b[1][5]) * 100, 2),
                                           round(float(b[1][6]) * 100, 2), b[1][1:4])
    fm = _rows(os.path.join(p, 'fastmice.tsv'))
    fm3 = _rows(os.path.join(p, 'fastmice_coco3.tsv'))
    for ds in DS:
        cand = [r for r in (fm3 if ds == 'coco' else fm) if r[0] == ds]
        b = _max_acc(cand, 1)
        out.setdefault('FastMICE', {})[ds] = (round(float(b[1][1]) * 100, 2), round(float(b[1][2]) * 100, 2),
                                              round(float(b[1][3]) * 100, 2), 'cntTimes mean')
    for meth in ('LMVSC', 'UDBGL', 'FastMICE'):
        for ds in DS:
            got = out[meth][ds][0]
            want = CURRENT[ds][meth]
            if abs(got - want) > 0.005:
                sys.exit('ACC key mismatch %s/%s: computed %.2f != manuscript %.2f' % (meth, ds, got, want))
    return out


def replay(run_dir):
    cells = {}
    for f in sorted(os.listdir(run_dir)):
        if not f.endswith('.json') or not f.startswith(('resid_', 'svd_')):
            continue
        c = json.load(open(os.path.join(run_dir, f), encoding='utf-8'))
        ds = c.get('ds') or c.get('key', '').split('|')[0]
        mode = 'resid' if f.startswith('resid_') else 'svd'
        arm = c.get('arm') or ('polar' if mode == 'resid' else 'svd')
        cells[(ds, mode, arm)] = c
    return cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rundir', required=True)
    ap.add_argument('--out-md', default=os.path.join(HERE, '_TABLE_NMI_ARI.md'))
    ap.add_argument('--out-json', default=os.path.join(HERE, '_table_nmi_ari.json'))
    a = ap.parse_args()
    cells = replay(a.rundir)
    expected = {(ds, m, arm) for ds in DS for m, arm in
                (('resid', 'polar'), ('resid', 'ls'), ('svd', 'svd'))}
    missing = sorted(expected - set(cells))
    if missing:
        sys.exit('missing replay cells: %s' % missing[:5])
    base = baselines()
    table = {}
    reasons = {}
    for ds in DS:
        table[ds] = {}
        for method in METHODS:
            table[ds][method] = {}
        # Ours / LS from the replay (formal only if replayed_acc_matched)
        for arm, col in (('polar', 'Ours'), ('ls', 'LS')):
            c = cells[(ds, 'resid', arm)]
            if c.get('status') != 'replayed_acc_matched':
                reasons.setdefault((ds, col), c.get('status'))
            else:
                m = c['metrics']
                table[ds][col] = dict(ACC=round(m['ACC'], 2), NMI=round(m['NMI'], 2), Purity=round(m['Purity'], 2),
                                      ARI=round(m['ARI_pct'], 2), source='replay (ten stored ACC matched)',
                                      config=c['config'])
        c = cells[(ds, 'svd', 'svd')]
        if c.get('status') == 'replayed_acc_matched':
            m = c['metrics']
            table[ds]['SVD'] = dict(ACC=round(m['ACC'], 2), NMI=round(m['NMI'], 2), Purity=round(m['Purity'], 2),
                                    ARI=round(m['ARI_pct'], 2), source='replay (ten stored ACC matched)')
        else:
            reasons[(ds, 'SVD')] = c.get('status')
        # MATLAB baselines from the original stored rows
        for meth in ('LMVSC', 'UDBGL', 'FastMICE'):
            acc, nmi, pur, cfg = base[meth][ds]
            table[ds][meth] = dict(ACC=acc, NMI_original=nmi, Purity_original=pur, config=cfg,
                                   source='original TSV, ACC-winning row', ARI=None)
        table[ds]['SMVSC'] = dict(ACC=CURRENT[ds]['SMVSC'], source='Table I (ACC only stored)',
                                  note='per-cell NMI/Purity/ARI not stored')
    md = ['# Table I/II 的可追溯 NMI / ARI / Purity（补指标重放）', '',
          '原则：只发布 `replayed_acc_matched` 的重放指标；`replayed_mean_only`/失败格留缺并注明原因；不按 NMI/ARI 重新择优；不拿新运行冒充原读出。', '',
          '定义：ACC=Hungarian 全样本；Python NMI=sklearn 算术归一 ×100；MATLAB NMI=MI/max(H1,H2) ×100（**两种定义不同**，逐行标来源）；Purity 两实现一致；ARI=sklearn 原始值（可负）与 ×100。', '',
          '## Table I（ACC 与补指标；ACC 为现稿打印值）', '',
          '| 数据 | 方法 | ACC | NMI | ARI(×100) | Purity | 状态/来源 |', '|---|---|---:|---:|---:|---:|---|']
    for ds in DS:
        for meth in METHODS:
            row = table[ds].get(meth) or {}
            if 'ACC' not in row:
                md.append('| %s | %s | %.2f | — | — | — | 缺: %s |' % (
                    ds, meth, CURRENT[ds][meth], reasons.get((ds, meth), 'no formal replay')))
                continue
            nmi = row.get('NMI', row.get('NMI_original'))
            pur = row.get('Purity', row.get('Purity_original'))
            ari = row.get('ARI')
            md.append('| %s | %s | %.2f | %s | %s | %s | %s |' % (
                ds, meth, row['ACC'],
                ('%.2f' % nmi) if nmi is not None else '缺',
                ('%.2f' % ari) if ari is not None else '缺',
                ('%.2f' % pur) if pur is not None else '缺', row.get('source', '')))
    md += ['', '## Table II（Ours / LS 两臂，ACC 为现稿打印值）', '',
           '| 数据 | Ours ACC | LS ACC | Ours NMI | LS NMI | Ours ARI | LS ARI |', '|---|---:|---:|---:|---:|---:|---:|']
    for ds in DS:
        o, l = table[ds].get('Ours', {}), table[ds].get('LS', {})
        md.append('| %s | %.2f | %.2f | %s | %s | %s | %s |' % (
            ds, CURRENT[ds]['Ours'], CURRENT[ds]['LS'],
            ('%.2f' % o['NMI']) if 'NMI' in o else '缺',
            ('%.2f' % l['NMI']) if 'NMI' in l else '缺',
            ('%.2f' % o['ARI']) if 'ARI' in o else '缺',
            ('%.2f' % l['ARI']) if 'ARI' in l else '缺'))
    md += ['', '## 缺失与说明', '',
           '- SMVSC 六个 Python 格：原始文件只存 ACC（`_vs_out_fixed_releasedz/*.json` 的 accs），未存 NMI/Purity/ARI → 留缺；YTF20 的 NMI/Purity 见 m2 released-code TSV（该格入表路径仍待核，不混入主表）。',
           '- SVD YTF10/NUSWIDEOBJ：存储 accs 属 plain variant，无 rownorm 十值参考 → `replayed_mean_only`，正式列留缺；仅均值匹配可作诊断。',
           '- LMVSC/UDBGL/FastMICE：NMI/Purity 来自**原 ACC 获胜行**（同一次运行、同一配置）；MATLAB 侧从未存 ARI 且无逐 seed 标签 → ARI 留缺；NMI 为 MATLAB `MutualInfo` 定义。',
           '- Ours/LS/SVD（5 matched）：重放十 ACC 与存储十值逐项匹配（≤1e-9）后才发布；原标签未存，故为「匹配重放的指标」，非恢复的原指标。',
           '- 详细证据：`_table_metrics_cells/<run>/status.tsv` 与逐格 JSON（含 config、stored_accs、diagnostics）。']
    open(a.out_md, 'w', encoding='utf-8').write('\n'.join(md) + '\n')
    json.dump(dict(table=table, reasons={str(k): v for k, v in reasons.items()},
                   definitions='see docstring', run_dir=a.rundir),
              open(a.out_json, 'w', encoding='utf-8'), indent=1)
    print(json.dumps(dict(status='ok', out_md=a.out_md, cells=len(cells))), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
