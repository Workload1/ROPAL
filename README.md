# ROPAL

**Row-Orthonormal Alignment to the Consensus for Anchor-Graph Multi-Modal Clustering**

Reference implementation and reproduction package for ROPAL, a one-step anchor-graph method for
multi-modal clustering, together with the free-alignment ablation arm used in the paper.

ROPAL builds one anchor graph per modality, keeps the per-modality coefficients on the simplex, and
aligns them to a shared consensus embedding. The distinguishing choice is the constraint on the
per-modality alignment factor: ROPAL forces it to have **orthonormal rows** (arm `polar`), while the
ablation arm uses a free least-squares alignment (arm `ls`). Every block of the solver is closed form:
the anchor basis and the consensus are polar factors, and the coefficients are simplex projections.

**Status:** the manuscript is under review. This repository is provided so that the reported results
can be checked; it will be updated when the paper is published.

## Contents

| path | what it is |
|---|---|
| `solver/run_cell.py` | config-driven single-cell runner: loads `data/<name>.mat`, runs one alignment arm, prints the ten-readout ACC / NMI / Purity and the deviation from the reported value |
| `solver/arms_wide.py` | the audited arm implementation (`polar` / `ls`, plus the coefficient-pinned `pf` variant) behind the arm comparison; same alternating updates as `run_cell` |
| `solver/smvagc_sf.py` | preprocessing and metric helpers, plus a faithful Python port of the public SMVAGC-SF baseline |
| `solver/soft_sweep.py` | soft-orthogonality family: interpolates the alignment factor between free LS (`w=0`) and strict polar (`w=1`); e.g. `python -m solver.soft_sweep --config configs/datasets/ccv.json --w 1` |
| `metrics/ccv_grid.py` | 36-candidate CCV grid and ACC-only summary (`--manifest` / `--summarize`) |
| `metrics/ccv_report.py` | strict evidence aggregator for the CCV replacement table |
| `metrics/table_nmi_ari_report.py` | NMI / ARI / Purity companion-table generator (evidence tooling) |
| `configs/datasets/*.json` | everything that identifies one cell of Table I/II: data file, shape, preprocessing, and the winning configuration per arm with the reported accuracy |
| `configs/README.md` | configuration schema |
| `tests/test_ccv_gates.py` | no-fit synthetic regression for the grid/summary/report logic (no data, no network, no fitting) |
| `tests/test_real_data.py` | real-data check of the two CCV cells against the shipped data |
| `data/CCV.mat` | CCV export used for the CCV rows (shipped, 3.1 MB) |
| `verification/local_run.txt` | output of all checks below on the release machine |
| `docs/REPRODUCING.md` | environment, commands, determinism, and scope |
| `docs/DATASETS.md` | dataset identities, format, download mirror, terms |

## Requirements

Python 3.10+ (verified with 3.11), `numpy`, `scipy`, `scikit-learn`; no GPU. Installation:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On Windows, use `set VAR=1` instead of `export VAR=1` in the commands below.

## Quick start

Run from the repository root, with numerical libraries forced to one thread (the reported grids were
produced this way):

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

# 1. grid/report logic regression (synthetic, ~1 s, no data needed)
python tests/test_ccv_gates.py

# 2. the two CCV cells reported in the paper (shipped data, ~15 s each)
python -m solver.run_cell --config configs/datasets/ccv.json --arm polar   # mean ACC 24.080909
python -m solver.run_cell --config configs/datasets/ccv.json --arm ls      # mean ACC 20.404547

# 3. the same two cells as an automated check (exit status 0 = pass)
python tests/test_real_data.py
```

Both CCV cells reproduce **exactly** (difference 0.000000) in `verification/local_run.txt`; the
runner exits non-zero when a reproduction is more than `--tol` (default 0.05 accuracy points) away
from the value recorded in the configuration.

## Configuration-driven runs

A cell is fully described by one JSON file under `configs/datasets/`; the schema is documented in
[`configs/README.md`](configs/README.md). Any MAT file can be used without editing the config:

```bash
python -m solver.run_cell --config configs/datasets/YTF10.json --arm polar --data /path/to/YTF10.mat
```

`solver.run_cell` prints the ten per-seed accuracies, their mean and spread, NMI and Purity, and the
difference from `expected_acc`; its exit status makes a config usable as a regression test.

## Determinism

| component | setting |
|---|---|
| sample order | file order, no shuffle, no subsampling |
| preprocessing | per-view `mapstd` (zero mean, unit variance, `ddof=1`) per feature |
| anchors | k-means, `random_state=0`, `n_init=30`, `max_iter=200` |
| random initialisation of the consensus | `numpy.random.default_rng(7)` |
| readout | row-normalised embedding, ten k-means seeds `0..9`, `n_init=10` |
| aggregation | mean over the ten readouts; spread = sample sd (`ddof=1`) |
| numerical libraries | `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1` |

A configuration, this code, and the single-thread setting determine the reported value.

## Data

**CCV is distributed with this repository** as `data/CCV.mat` (MAT v5, `cell` format: `X` is a
1 x 3 cell of 6773 x 20 matrices and `Y` holds the 20-class labels). It is the exact export used for
the two CCV cells above.

**The seven large benchmarks are not distributed here**: IAPR TC-12, MIRFLICKR, YouTube Faces
(YTF10 / YTF20), NUS-WIDE, AwA animals and MS-COCO. They stay under their providers' terms and range
up to ~650 MB; three of them exceed GitHub's 100 MB per-file limit, and the set is kept together. A
mirror is available from Baidu Netdisk:

- link: <https://pan.baidu.com/s/1tT9oT_goKJyHDSRAFGxpaA?pwd=gnk3>
- extraction code: `gnk3`

Download and place each file as `data/<name>.mat` (the names are the config file stems, e.g.
`data/YTF10.mat`); `.gitignore` excludes `data/*.mat` except `data/CCV.mat`, so a local download is
never committed by accident. Format and per-dataset shapes are in [`docs/DATASETS.md`](docs/DATASETS.md).

## Reproducibility scope

The two CCV cells are reproduced end to end from the shipped data in `verification/local_run.txt`.
The seven-dataset configs record the evaluated configuration and the accuracy reported in the paper;
those files are not shipped, and replaying a stored seven-dataset cell with the released code is
sensitive to the feature export and to the clustering-library version (the paper states this
explicitly). Treat the seven-dataset configs as the record of what was evaluated, and the CCV cells
as the runnable reproduction path. Details in [`docs/REPRODUCING.md`](docs/REPRODUCING.md).

## Citation

The manuscript is under review. Until it is published, please cite the software via
[`CITATION.cff`](CITATION.cff):

```bibtex
@software{gong2026ropal,
  title  = {ROPAL: Row-Orthonormal Alignment to the Consensus for
            Anchor-Graph Multi-Modal Clustering},
  author = {Gong, Zeliang},
  year   = {2026},
  note   = {Manuscript under review; reference implementation},
  url    = {https://github.com/Workload1/ROPAL}
}
```

## License

The code and the shipped CCV export are distributed under the [MIT License](LICENSE) for the code;
the CCV data remain subject to the original CCV provider terms (see
[`docs/DATASETS.md`](docs/DATASETS.md)). Third-party baseline code is not redistributed here.

## Acknowledgements

The SMVAGC-SF port in `solver/smvagc_sf.py` follows the authors' public release
(<https://github.com/wangsiwei2010/SMVAGC-SF>) line by line. Numerical work uses
[NumPy](https://numpy.org), [SciPy](https://scipy.org) and
[scikit-learn](https://scikit-learn.org).
