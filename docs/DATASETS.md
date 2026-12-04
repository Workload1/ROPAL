# Datasets

The paper evaluates CCV plus seven multi-modal benchmarks. Only CCV is redistributed with this
repository; the seven benchmarks are downloaded separately and placed under `data/`.

## CCV (shipped)

| | |
|---|---|
| file | `data/CCV.mat` (3.1 MB) |
| format | MAT v5, `format: cell` — `X` is a `1 x 3` cell of `6773 x 20` feature matrices, `Y` is the `6773 x 1` label vector |
| identity | n = 6773, V = 3 views, d = 20 per view, k = 20 classes |
| provenance | Columbia Consumer Video, 20-class subset, exported to MAT for this repository |
| terms | original CCV provider terms apply; it is redistributed here only so that the two CCV cells of the paper can be reproduced |

The export is class-sorted and is used **without shuffling**, exactly as in the reported runs. The
solver applies per-view `mapstd` (zero mean, unit variance, `ddof=1`) at load time.

## The seven benchmarks (not distributed)

| dataset | file expected at | n | V | k | per-view dimensions |
|---|---|---:|---:|---:|---|
| `animals` | `data/animals.mat` | 10158 | 2 | 50 | 4096, 4096 |
| `coco` | `data/coco.mat` | 28435 | 2 | 79 | — (archived row; replaced by CCV in the main tables) |
| `flickr` | `data/flickr.mat` | 12154 | 2 | 6 | 100, 100 |
| `iaprtc12` | `data/iaprtc12.mat` | 7855 | 2 | 6 | 100, 100 |
| `NUSWIDEOBJ` | `data/NUSWIDEOBJ.mat` | 30000 | 5 | 31 | — |
| `YTF10` | `data/YTF10.mat` | 38654 | 4 | 10 | 944, 576, 512, 640 |
| `YTF20` | `data/YTF20.mat` | 63896 | 4 | 20 | — |

### File format

`format: "views"`: MAT v5 with one variable per view, `v1 ... vV` (each `n x d_v`, float), and the
label vector `y` (`n x 1`). Raw feature values; the solver applies the per-view `mapstd`
standardisation itself, so the files must **not** be pre-standardised.

### Download

A mirror of the seven MAT exports is available from Baidu Netdisk:

- link: <https://pan.baidu.com/s/1tT9oT_goKJyHDSRAFGxpaA?pwd=gnk3>
- extraction code: `gnk3`

Place each file as `data/<name>.mat`, where `<name>` is the config file stem (e.g. `data/YTF10.mat`),
then run, for example:

```bash
python -m solver.run_cell --config configs/datasets/YTF10.json --arm polar
```

### Why they are not in the repository

- Size: the exports range from 6.7 MB to 656 MB; YTF10, YTF20 and animals exceed GitHub's 100 MB
  per-file hard limit, and the set is kept together rather than split.
- Terms: the features are derived from datasets released by their original providers (IAPR TC-12,
  MIRFLICKR, YouTube Faces, NUS-WIDE, AwA, MS-COCO) under those providers' terms.

`.gitignore` therefore excludes `data/*.mat` except `data/CCV.mat`.

## Preprocessing and evaluation protocol

- Per view: `mapstd` maps every feature to zero mean and unit variance (`ddof=1`); no shuffle, no
  dimensionality reduction before the solver.
- Cluster count `k` is the number of classes of the dataset and is given in each config.
- Readout: the consensus embedding is row-normalised, then k-means is run with ten seeds `0..9`
  (`n_init=10`); ACC (Hungarian matching), NMI, Purity and ARI are averaged over the ten readouts.
- Anchor count `m` must satisfy `k <= m <= min_v d_v`; the configs record the winning configurations
  under that constraint.

## Scope caveat for the seven benchmarks

The seven-dataset configs record the configurations evaluated for the paper and the accuracies
reported there. Replaying a stored cell with the released code is sensitive to the feature export and
to the clustering-library version (see `docs/REPRODUCING.md` and the manuscript). The shipped CCV
export and its two cells are the end-to-end verified reproduction path.
