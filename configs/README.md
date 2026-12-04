# Configuration files

Everything that identifies a cell of Table I/II is in `configs/datasets/<name>.json`. The runner reads it and
needs nothing else:

```bash
python -m solver.run_cell --config configs/datasets/ccv.json --arm polar
```

## Schema

| field | meaning |
|---|---|
| `name` | dataset name as used in the paper |
| `format` | `views` = MAT with `v1..vV` (n x d_v) and `y`; `cell` = MAT with `X` (1 x V cell) and `Y` |
| `file` | path inside the repository, relative to the repo root (`data/<name>.mat`) |
| `n`, `k`, `views` | samples, classes, per-view feature dimensions (empty if not tabulated) |
| `preprocessing` | `per-view mapstd`: zero mean, unit variance (ddof=1) per feature |
| `source`, `license` | provenance and terms |
| `winners.polar`, `winners.ls` | for each alignment arm: `mult` (m/k), `m`, `lam`, `iters`, `init`, and `expected_acc`, the ten-readout mean reported in the paper |

## Adding a dataset

1. Put the MAT file under `data/<name>.mat` (or anywhere, and pass `--data`).
2. Copy an existing config and change `name`, `file`, `n`, `k`, `views`.
3. Run both arms once and record the ten-readout means as `expected_acc`.

The runner exits non-zero when a reproduction lands more than `--tol` (default 0.05 accuracy points) away from
`expected_acc`, so a config doubles as a regression test.

> `expected_acc` is the value recorded when the paper's run was produced. It is a regression
> reference, not an environment-independent constant: the anchor k-means is library-version
> sensitive, so a different scikit-learn version can move the last digits (e.g. 87.78 vs 87.80).
