# Reproducing the reported cells

## Environment

- Python 3.10+ (the release run used 3.11.15).
- `pip install -r requirements.txt` — NumPy, SciPy, scikit-learn (the release run used
  numpy 2.4.6, scipy 1.17.1, scikit-learn 1.9.0).
- No GPU and no MATLAB. Only the CPU and the standard scientific Python stack are needed.
- The reported grids were produced with numerical libraries pinned to one thread:

  ```bash
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
  ```

  (Windows: `set OMP_NUM_THREADS=1` etc.) The same setting is used by `tests/test_real_data.py`.

Run every command from the repository root.

## 1. Grid/report logic check (no data, no fitting)

```bash
python tests/test_ccv_gates.py
```

Synthetic 72-cell grid through the real summary/report code; expected last line `SELFTEST PASS`,
exit status 0. Takes about a second.

## 2. The two CCV cells (shipped data)

```bash
python -m solver.run_cell --config configs/datasets/ccv.json --arm polar
python -m solver.run_cell --config configs/datasets/ccv.json --arm ls
```

Expected from the shipped `data/CCV.mat` (ten readouts, k-means seeds 0..9):

| arm | config (m/k, lambda, sweeps, init) | ACC | NMI | Purity |
|---|---|---:|---:|---:|
| `polar` | 1.0, 10, 50, rand | **24.080909** | 19.4105 | 26.7946 |
| `ls` | 1.0, 0.1, 15, eye | **20.404547** | 15.6992 | 23.0695 |

Each run prints the ten per-seed accuracies, their mean and sd, NMI, Purity, the difference from the
value recorded in the config, and the elapsed time; it exits 0 when the difference is within `--tol`
(default 0.05 accuracy points). The two cells above reproduce with difference 0.000000 in
`verification/local_run.txt`.

The automated equivalent is:

```bash
python tests/test_real_data.py      # exit status 0 = both cells pass
```

## 3. Configuration-driven runs

A cell is fully described by one JSON file in `configs/datasets/`; the schema is in
[`../configs/README.md`](../configs/README.md). The runner can be pointed at a MAT file elsewhere
without editing the config:

```bash
python -m solver.run_cell --config configs/datasets/YTF10.json --arm polar --data /path/to/YTF10.mat
```

`solver/arms_wide.py` runs the same alternating scheme from a raw MAT file and writes a JSON record
(per-seed accuracies, mean, sd, and a monotonicity flag for the tracked objective):

```bash
python -m solver.arms_wide --data data/CCV.mat --format cell --arm polar \
    --mult 1.0 --lam 10 --iters 50 --init rand --out /tmp/ccv_polar.json
```

`solver/smvagc_sf.py` additionally contains the SMVAGC-SF baseline port. Its grid can be run on any
`views`-format MAT file once the benchmark is downloaded:

```bash
python solver/smvagc_sf.py --data data/YTF10.mat
```

## Determinism

See the determinism table in the [README](../README.md#determinism). In short: no shuffling, fixed
anchor seed (`0`), fixed consensus initialisation generator (`7`), readout seeds `0..9`, single-thread
linear algebra. A configuration plus this code and that thread setting determines the value.

## Scope

- **Verified end to end here:** the two CCV cells in section 2, and the grid/report regression in
  section 1. `verification/local_run.txt` records the exact commands, environment and output.
- **Not verified here:** the seven benchmark cells. Their configs record the evaluated configuration
  and the accuracy reported in the paper, but the seven feature exports are not redistributed (see
  [`DATASETS.md`](DATASETS.md)), and replaying a stored seven-dataset cell with the current code is
  sensitive to the feature export and to the clustering-library version. The manuscript states this
  sensitivity explicitly; the configs are the record of what was evaluated, not a guarantee of
  bit-level replay.
- **Evidence tooling, not a standalone reproduction path:** `metrics/ccv_grid.py`,
  `metrics/ccv_report.py` and `metrics/table_nmi_ari_report.py` are the scripts used to freeze the
  CCV candidate grid and to build the evidence tables. They expect run directories / baseline TSVs
  produced by the author's pipeline, which are not redistributed; they are included for transparency.
