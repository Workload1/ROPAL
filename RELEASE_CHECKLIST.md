# RELEASE_CHECKLIST — ROPAL v0.1.0

Prepared on 2026-12-04 for the restored release tree at `paper_readout/release_repo` (all paths below
are relative to that directory). The tree contains **27 files, 3.25 MB in total**, is not a git
repository yet, and has no file anywhere near GitHub's 100 MB limit.

## 1. File inventory

### Repository metadata

| file | size | purpose |
|---|---:|---|
| `README.md` | 7.3 KB | what ROPAL is, status (under review), layout, quick start (CCV cells), determinism table, data statement (CCV shipped / seven datasets via mirror), citation, license |
| `CITATION.cff` | 0.9 KB | Citation File Format entry: Zeliang Gong, UESTC, `gong_zeliang@163.com`, license MIT |
| `LICENSE` | 1.1 KB | MIT License, `Copyright (c) 2026 Zeliang Gong` |
| `requirements.txt` | 42 B | numpy / scipy / scikit-learn |
| `.gitignore` | 0.3 KB | `__pycache__`/`*.pyc`; `data/*.mat` except `data/CCV.mat`; `runs/` |

### Configurations

| file | purpose |
|---|---|
| `configs/README.md` | schema of a dataset config; how to add a dataset (no sha256 field anymore) |
| `configs/datasets/ccv.json` | CCV cell: `format: cell`, `file: data/CCV.mat`, winning config per arm, `expected_acc` 24.080909 / 20.404547 |
| `configs/datasets/{animals,coco,flickr,iaprtc12,NUSWIDEOBJ,YTF10,YTF20}.json` | the seven benchmark cells: `file: data/<name>.mat`, shape, preprocessing, winning config per arm, paper-reported `expected_acc` |

### Data

| file | size | purpose |
|---|---:|---|
| `data/CCV.mat` | 3.1 MB | CCV MAT export (`X` 1x3 cell of 6773x20, `Y` 6773 labels, k=20); the only data file distributed |

### Code

| file | size | purpose |
|---|---:|---|
| `solver/run_cell.py` | 7.2 KB | config-driven runner: load `data/<name>.mat`, run one arm (`polar` / `ls`), print ten per-seed ACC/NMI/Purity and the deviation from `expected_acc`; exit 0/1 |
| `solver/arms_wide.py` | 6.0 KB | audited arm implementation (`polar` / `ls` / `pf`) with feasibility handling and a CLI that writes a per-cell JSON record |
| `solver/smvagc_sf.py` | 11.7 KB | preprocessing/metric helpers plus a faithful Python port of the public SMVAGC-SF baseline |
| `metrics/ccv_grid.py` | 17.6 KB | CCV 36-candidate grid: manifest, single-cell run, ACC-only summary (`--manifest` / `--summarize`) |
| `metrics/ccv_report.py` | 26.4 KB | strict evidence aggregator for the CCV replacement table (needs external run material; documented as such) |
| `metrics/table_nmi_ari_report.py` | 11.7 KB | NMI / ARI / Purity companion-table generator (evidence tooling; external run material not shipped) |
| `tests/test_ccv_gates.py` | 11.9 KB | no-fit synthetic regression for grid/summary/report logic (24 checks) |
| `tests/test_real_data.py` | 2.3 KB | runs both CCV cells through `solver.run_cell` and asserts ACC within ±0.05 of the configured value |

### Docs and evidence

| file | purpose |
|---|---|
| `docs/REPRODUCING.md` | environment, the three commands, expected CCV values, determinism, scope/caveats |
| `docs/DATASETS.md` | CCV identity shipped; seven benchmark identities, MAT format, Baidu mirror link + code `gnk3`, size/license reasons for not shipping, protocol |
| `verification/local_run.txt` | full local verification log: environment, commands, output, exit codes |

### Intentionally absent

- `scripts/verify_data.py` and every sha256/md5 data check: **deliberately not created** (removed from
  configs, README, docs and code).
- The seven benchmark MAT exports (6.7 MB – 656 MB each), all run caches, baseline TSVs, MATLAB
  baseline code, paper sources and internal evidence files.
- `solver/__pycache__` and any `runs/` output.

## 2. Verified locally (single-threaded: OMP/OPENBLAS/MKL/NUMEXPR=1)

Full log with commands and outputs: [`verification/local_run.txt`](verification/local_run.txt).

| check | result |
|---|---|
| compile every shipped module (`python -m py_compile ...`) | PASS |
| import every shipped module as a package | PASS (`imports OK`) |
| `python tests/test_ccv_gates.py` | PASS — `SELFTEST PASS`, all 24 checks, exit 0 |
| `python tests/test_real_data.py` | PASS — `REALDATA PASS`, exit 0 |
| `python -m solver.run_cell --config configs/datasets/ccv.json --arm polar` | PASS — mean ACC **24.080909**, NMI 19.4105, Purity 26.7946, difference **+0.000000**, exit 0 |
| `python -m solver.run_cell --config configs/datasets/ccv.json --arm ls` | PASS — mean ACC **20.404547**, NMI 15.6992, Purity 23.0695, difference **+0.000000**, exit 0 |

Additional manual smoke checks (not in the log):

| check | result |
|---|---|
| `python -m metrics.ccv_grid --manifest` | OK — 72 expected cells, 288 infeasible declared cells recorded |
| `python -m metrics.ccv_grid --arm polar --mult 1 --lam 10 --iters 50 --init rand` on `data/CCV.mat` | OK — ACC 24.0809 (confirms the rewritten self-contained fitting path matches `run_cell`) |
| `python -m solver.arms_wide --data data/CCV.mat --format cell --arm ls ...` | OK — mean 20.404547, sd 0.0388, `monotone: true` |
| `python solver/smvagc_sf.py --data <synthetic views MAT>` | OK — grid completes and reports a best cell |
| `tests/test_ccv_gates.py` from an unrelated working directory | PASS |
| `CITATION.cff` parsed as YAML; all 8 configs parsed as JSON | OK |
| `.gitignore` in a throwaway git repo | `data/CCV.mat` staged, `data/YTF10.mat` ignored |
| largest file / total size | `data/CCV.mat` 3.1 MB / 3.25 MB total — no GitHub file-size risk |
| grep for host paths, internal module names (`_nc_core`, `_table_metrics_*`, `_mltsv`, `paper_readout`), sha256/md5 | nothing in code or docs; only the verification log contains the local absolute path |

## 3. Restore / edit log

- **Data path simplification**: every `configs/datasets/*.json` now uses `"file": "data/<name>.mat"`
  (was `data/benchmarks/...`); the `sha256` field was deleted from all eight configs.
- **sha256 removal**: `metrics/ccv_grid.py` no longer hashes CCV or writes `sha256` into cells/manifest;
  README/docs/configs contain no sha256 verification instructions; `scripts/verify_data.py` was not created.
- **Repo name**: README, CITATION.cff and docs say **ROPAL**; the local directory keeps the name
  `release_repo`.
- **Restored files** (copied from the project copies and made repo-relative, with no external deps):
  `solver/smvagc_sf.py` ← `_smvagc_sf.py`; `solver/arms_wide.py` ← `_audit_code/_arms_wide.py`;
  `metrics/ccv_grid.py` ← `_ccv_grid.py` (rewritten to be self-contained: scipy loader + local fit/metrics);
  `metrics/ccv_report.py` ← `_ccv_report.py`; `metrics/table_nmi_ari_report.py` ← `_table_nmi_ari_report.py`;
  `tests/test_ccv_gates.py` ← `_test_ccv_gates.py` (imports now `metrics.ccv_grid` / `metrics.ccv_report`,
  repo root on `sys.path`); `data/CCV.mat` ← `_mmdl/CCV.mat`.
- **Size problem handled**: deleted the oversized copies that were in the cleared tree —
  `data/YTF10.mat` (400 MB), `data/NUSWIDEOBJ.mat` (73 MB), `data/flickr.mat` (10.6 MB),
  `data/iaprtc12.mat` (6.7 MB). Their originals remain at
  `paper_readout/_datasets/<name>/<name>.mat`; `.gitignore` now excludes `data/*.mat` except
  `data/CCV.mat`, and docs explain the mirror download.
- New files written: `LICENSE`, `CITATION.cff`, `requirements.txt`, `.gitignore`, `README.md`,
  `configs/README.md`, `docs/REPRODUCING.md`, `docs/DATASETS.md`, `tests/test_real_data.py`,
  `verification/local_run.txt`, this checklist.

## 4. Manual confirmations before upload

- [ ] **Repository name**: GitHub repo to be created as **ROPAL**; the local directory stays
  `release_repo`. (README/CITATION already say ROPAL.)
- [ ] **Owner / visibility**: decide the owning account and whether the repo starts private or public.
  `CITATION.cff` intentionally has **no** `repository-code`, and README's BibTeX has a literal
  `<owner>` placeholder — fill both in with the final URL before going public.
- [ ] **LICENSE**: MIT with `Copyright (c) 2026 Zeliang Gong` — confirm holder string and year.
- [ ] **Authorship**: `CITATION.cff` lists only Zeliang Gong (the paper's sole author). Add any
  co-authors or funding/acknowledgement text if needed.
- [ ] **CCV redistribution terms**: the repo ships `data/CCV.mat` (3.1 MB). Confirm that the CCV
  provider's terms permit redistributing this export (README and `docs/DATASETS.md` currently state
  that the original CCV terms apply and why the file is included).
- [ ] **Seven-dataset `expected_acc` values**: these are the accuracies reported in the paper and were
  **not re-verified here** (the feature exports are not shipped). The paper states that replaying a
  stored cell is sensitive to the feature export and the clustering-library version. Decide whether to
  keep them as configuration records (current wording in README / `docs/REPRODUCING.md`) or to
  remove/annotate those rows.
- [ ] **Hugging Face mirror**: decide whether to also host the seven MAT exports on Hugging Face. If
  yes, add that link next to the Baidu link in `docs/DATASETS.md` and the README.
- [ ] **`verification/local_run.txt`**: it contains the local absolute path and Python environment
  path of the release machine. Keep as evidence, or regenerate under a neutral path before publishing.
- [ ] **Git identity**: set `git config user.name` / `user.email` for the release commit author.
- [ ] **Do not nest**: the parent workspace `D:\LS_MDC\LargeMvC-Net_ACMMM_2025` is itself a git
  repository. Copy `release_repo` to a standalone location before `git init` (or init inside and never
  `git add` it to the parent repo).
- [ ] **No data added later by accident**: after downloading benchmark files for local runs, check
  `git status` — `.gitignore` should keep them out; only `data/CCV.mat` may be committed.

## 5. Suggested git command sequence

```bash
# 0. from a standalone copy, not inside the parent workspace repository
cp -r paper_readout/release_repo /path/to/ROPAL        # adjust paths
cd /path/to/ROPAL

# 1. sanity: no oversized or ignored data files
find . -type f -size +50M                              # expect only nothing / .git internals
git init -b main
git add .
git status --short                                     # expect data/CCV.mat staged, no *.mat otherwise
git ls-files -s | wc -l                                # 27 files expected

# 2. preview and commit
git diff --cached --stat
git commit -m "ROPAL v0.1.0: reference implementation and CCV reproduction"

# 3. publish
git remote add origin https://github.com/<owner>/ROPAL.git
git push -u origin main

# 4. optional release tag
git tag -a v0.1.0 -m "ROPAL v0.1.0 (manuscript under review)"
git push origin v0.1.0
```

Before `git push`, verify the pushed size stays small: `git count-objects -vH` should report a few MB
(the repository is 3.25 MB of working tree, dominated by `data/CCV.mat`).
