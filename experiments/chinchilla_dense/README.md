# Dense Chinchilla IsoFLOP sweep

Result: `../../docs/chinchilla_dense.png`; write-up in `../../docs/research-log.md` (2026-10-19).

The model, data and loss come from the notebook: `common.py` executes its cells verbatim. Run from this folder with the project venv:

1. `lr_pilot.py`: peak-LR pilot over model shapes (2,000 steps each).
2. `sweep.py` -> `sweep2.py` -> `sweep3.py` -> `sweep4.py`: the grid, built up in rounds. Each round reads the previous round's snapshot and skips runs already done. To rerun from scratch, before each later round copy `sweep.json` to the snapshot it reads (`cp sweep.json sweep_v1.json` before `sweep2.py`, `sweep_v2.json` before `sweep3.py`, `sweep_v3.json` before `sweep4.py`). The snapshots aren't kept here; `sweep.json` holds all 563 runs. `lr_pilot.py` writes `lr_pilot.json` (not kept).
3. `floor.py`: exact irreducible loss of the eval set (writes `floor.json`).
4. `analyze2.py out.png`: IsoFLOP fits and the figure (L >= 2 family only); writes `analysis.json`.

## v2 (tighter rerun, 2026-10-19): `docs/chinchilla_dense_v2.png`

Same harness plus `common2.py` (exact parameter count, exact training FLOPs incl. attention and unembedding, optional data subset).

1. `rep_test.py`: does repeating data change the loss? Same config and compute on all vs half the training data (writes `rep_test.json`).
2. `sweep5.py`: L = 2 family (d = 8..80), 6 budgets 1e11..5e12, at most 4 epochs, 4 LRs spaced 2x (extended automatically if the best is at an edge), seeds 0-2 for LR choice + seeds 3-4 at the chosen LR (writes `sweep5.json`, 575 runs, ~95 min on an RTX 4060 Laptop).
3. `analyze3.py out.png`: fits, sensitivity checks and seed bootstrap (writes `analysis3.json`).
