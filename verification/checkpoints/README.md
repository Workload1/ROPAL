# Archived checkpoints for the two platform-sensitive cells

These files fix the two non-unique intermediate states described in `docs/REPRODUCING.md` section 4.

| file | cell | content | sha256 |
|---|---|---|---|
| `iaprtc12_polar_anchors.npz` | iaprtc12 / polar | {'arr_0': (100, 48), 'arr_1': (100, 48)} | `e982e993d35720fb` |
| `YTF10_ls_anchors.npz` | YTF10 / ls | {'arr_0': (944, 15), 'arr_1': (576, 15), 'arr_2': (512, 15), 'arr_3': (640, 15)} | `6c44090815111358` |
| `YTF10_ls_first_consensus.npy` | YTF10 / ls | {'array': (10, 38654)} | `deef48d39503977b` |

Replay recipe (archived values reproduced exactly on the Windows release stack):

1. Load the anchors and use them as the initial `A_v` instead of `initialize_anchors`.
2. For `YTF10 / ls`, run sweeps 1..T but replace the consensus after the first sweep with `YTF10_ls_first_consensus.npy`.
3. Keep the readout unchanged (ten k-means seeds, after row normalisation).

Verified: iaprtc12/polar `49.013367281986`; YTF10/ls `80.28017798934133`, with all ten per-seed values matching the archive.