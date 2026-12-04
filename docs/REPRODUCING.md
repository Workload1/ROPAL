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

## 4. Platform sensitivity of two cells (read this before re-running the full table)

Two steps of the solver are **not unique** when an intermediate matrix is rank deficient, and the
LAPACK build decides which completion is returned. On our export this affects two reported cells;
every other cell is stable to the same code.

**(a) Anchor basis (`initialize_anchors`).** The k-means centroids of standardised data have zero
weighted mean, so the `m` centroids are linearly dependent and the QR of their transpose is rank
`m-1`; the last column is an arbitrary completion. On `iaprtc12` the first `m-1` columns agree
across platforms to `1e-14`, while the last column differs in norm by `0.87` and `0.89` for the two
views. Replacing only that column with the archived one reproduces the ten archived accuracies
exactly (`49.013367`).

**(b) Polar factor of a rank-deficient consensus update (`polar`).** With `init=eye` the first
somewhat degenerate case is `YTF10`: the first ten samples all belong to class 8, the stacked
initial factor has rank 4 of 10, and the first `polar(S)` therefore completes a six-dimensional
null space arbitrarily. Feeding the *same* `S` to two different LAPACK builds (input relative
difference `7e-16`) returns row spaces whose principal cosines are
`[1, 1, 1, 1, .999, .990, .954, .034, .022, .015]`; the resulting ACC are `80.0308` (Windows
release) and `80.2802` (archived Linux run).

The same non-uniqueness shows up between two *Linux* interpreters on the same machine, which is
the case a reader is most likely to hit. The archived seven-dataset cells were produced with
`cv_pic` (`python 3.10.19`, `numpy 1.26.4`, `scipy 1.15.3`, `scikit-learn 1.7.2`); replaying the
sweep with `gzl8_largemvc` (`python 3.8.20`, `numpy 1.24.4`, `scipy 1.10.1`,
`scikit-learn 1.3.2`) reproduces the `init=rand` datasets bit for bit (`iaprtc12` `44.315722` /
`49.013367`, `flickr` `53.3067` / `58.6539`, `CCV` `20.3027` / `24.0809` — all differences
`0.00e+00`) but moves the `init=eye` ones:

| dataset (init=eye) | archived `cv_pic` | replayed `gzl8_largemvc` | delta |
|---|---:|---:|---:|
| `YTF10` free end (w=0) | 73.8477 | 73.28 | −0.57 |
| `animals` free end (w=0) | 62.4582 | 61.99 | −0.47 |
| `YTF20` free end (w=0) | 74.5399 (LS key, not this sweep) | 73.64 | see §5 |

Both environments are internally consistent: within one environment the curve is reproducible
point for point (re-running a cell gives the same value), and the two environments agree to the
second decimal for `init=rand` datasets. The disagreement is bounded by the rank-deficient
`polar` completion above, not by a coding difference.

**Consequence.** The archived values in `configs/datasets/*.json` were produced on one LAPACK build.
Re-running on a different stack reproduces them to `1e-4` in most cells but can drift by up to
`0.25-0.65` ACC in the two cells above. If you need the archived values bit-for-bit, pin the
numerical stack or load the archived anchor/initial state; if you are comparing methods on your own
data, the drift is far below the differences the paper reports and does not change any ranking.
**Archived checkpoints.** The two non-unique states for the affected cells are shipped under
[`verification/checkpoints/`](../verification/checkpoints/README.md) together with their SHA256
digests and the replay recipe. Loading them reproduces the archived ten per-seed values exactly
(`iaprtc12/polar 49.013367281986`, `YTF10/ls 80.28017798934133`); see that README for the steps.

## 5. Soft-family sweep

`solver/soft_sweep.py` exposes the one-parameter family that contains the two alignment arms. Only
the coupling factor `R_v = Z Z_v^T` is interpolated; the anchor basis `A_v = polar(X_v Z_v^T)` and
the consensus `Z = polar(sum_v R_v Z_v)` stay polar factors, which is what preserves `A_v' A_v = I`
and `Z Z' = I_k` and keeps every point of the family a point of the model.

    R_v(gamma) = U diag((sigma_i + gamma)/(1 + gamma)) V',   B_v = Z Z_v' = U diag(sigma) V'

    gamma = 0    ->  R_v = B_v            (the free arm, identical to --arm ls)
    gamma = inf  ->  R_v = U V' = polar   (the strict arm, identical to --arm polar)
    reported axis:  w = gamma/(1+gamma),   so w=0 is free-LS and w=1 is the strict ROPAL end.

`shrink(M, gamma)` solves `min_R ||R - B||_F^2 + gamma dist^2(R, {row-orthonormal})` exactly, so the
grid interpolates the model, not the numbers. The sweep always runs the `winners.polar` key
(`m`, `lam`, `iters`, `init`) of the configuration file.

```bash
# one cell (the endpoints are the arms already in Table I/II)
python -m solver.soft_sweep --config configs/datasets/ccv.json --w 1        # == --arm polar
python -m solver.soft_sweep --config configs/datasets/ccv.json --w 0        # == --arm ls
# interior of the family
python -m solver.soft_sweep --config configs/datasets/ccv.json --w 0.5
# data outside data/ (the seven benchmark exports are not redistributed)
python -m solver.soft_sweep --config configs/datasets/iaprtc12.json --w 0.5 \
    --data /path/to/iaprtc12.mat
```

`--w` is the only sweep parameter (`--seeds` defaults to 10, `--tol` to 0.05 ACC points). The script
prints the per-seed accuracies, their mean and sd, NMI, Purity, and — at `w = 0` and `w = 1` — the
difference from the value recorded in the configuration. `--json <path>` writes the same record for
batch use.

**Recommendation for a table.** A uniform grid in the reported axis is `w = 0, 0.1, ..., 1`
(11 points per dataset). Since `w=0` and `w=1` are the two arms of Table I/II, a soft-family table
only has to add the 9 interior cells per dataset; the endpoints can be copied from the existing
table unchanged.

**Reading the `w=0` endpoint.** `w=0` reproduces the *free arm at the polar key*. Where the LS winner
and the polar winner are the same key (`iaprtc12`, `flickr`) that is the released free-LS number
exactly. Where they differ (`YTF10` `lam=100` vs `1000`; `YTF20` `m=20,lam=10` vs `m=30,lam=1000`;
`NUSWIDEOBJ` `m=31,lam=1e3` vs `m=46,lam=1e6`; `animals` `m=75` vs `m=50`; `CCV` `lam=0.1,iters=15,
init=eye` vs `lam=10,iters=50,init=rand`) the `w=0` cell is a *different* quantity from the released
free-LS winner, and the script says so instead of failing. Comparing methods on a single grid key is
the limitation to state when quoting the `w=0` column.

**Platform note.** The family inherits the two non-uniquenesses of section 4, because both endpoints
run the same `initialize_anchors` / first-`polar` steps. On the archived LAPACK build the endpoints
reproduce the recorded values to `1e-6`; on the Windows release build `iaprtc12` moves by roughly
`-0.65` at `w=1` and `+0.33` at `w=0`, while `CCV` reproduces `24.080909` exactly. Interior cells
move with the endpoints.

**One environment per curve — do not mix.** A soft-family curve is only meaningful if every point on
it, including both endpoints, came from one environment and one batch. Concretely:

- `init=rand` datasets (`iaprtc12`, `flickr`, `CCV`) are environment-stable: both endpoints hit the
  recorded values exactly, in either of the two Linux stacks named in section 4(b), and the interior
  points agree to `1e-4` between them. Verified: `iaprtc12` at `w=0/0.1/.../1` is identical in
  `gzl8_largemvc` and `cv_pic`, including the interior peak at `w=0.6` (`50.1961` vs `50.1961`).
- `init=eye` datasets (`YTF10`, `YTF20`, `NUSWIDEOBJ`, `animals`) are **not** environment-stable:
  their endpoints move by up to `0.6` points between stacks. Take the whole curve from one run.
- The released `configs/datasets/*.json` values belong to the `cv_pic` stack. A curve produced on
  another stack will therefore sit slightly off the released endpoints even though every point of
  that curve is correct. Report which stack produced the curve, or quote the endpoints from the
  existing table and only the interior from the new run — never endpoints from one stack and
  interior from another.

**Interior points are not monotone.** `iaprtc12` peaks inside the family: `50.20` at `w=0.6`
(`gamma=1.5`) versus `49.01` at `w=1` and `44.32` at `w=0`, i.e. a `+1.19` gain over the strict end;
the peak reproduces in both Linux stacks. This point is not on the coarse `gamma in
{0, 0.1, 0.3, 0.5, 1, 3, 10, inf}` grid used earlier (that grid jumps from `gamma=1` to `gamma=3`),
which is why a `w`-uniform grid finds it and the older `gamma`-uniform grid did not. Any claim about
an interior optimum has to name the grid it was found on.

