# Dense vs MoE IsoFLOP sweep (notebook implementation, as-is)

Figures: `../../docs/moe_isoflop_curves.png`, `../../docs/moe_dense_vs_moe.png`, `../../docs/moe_diagnostics.png`. Write-up: `../../docs/research-log.md` (2026-10-22).

- `notebook_snapshot.ipynb`: the exact notebook tested (sha256 5f2370b1...). `harness.py` executes its implementation cells verbatim (data, models, MoE, `train_step_transformer`, `jitted_train_epoch`/`train`, `evaluate_model`) and its own test cells. The harness only picks configs, builds the train state with a given seed and peak LR (same recipe as `generate_train_state`), feeds reshuffled batches, counts FLOPs/params, and reads metrics (forward passes only).
- `sweep.py moe|dense`: main grid (budgets 1e11..5e12, <= 4 epochs). `extend.sh`: extra budgets 3e11, 7e11, 1.4e12 (+2e12) with <= 6 epochs. Both resume from `sweep_<kind>.json`.
- `floor_trunc.py`: exact floor for the truncated eval set (29,952 examples) -> `floor.json`.
- `analyze.py OUTDIR`: fits, bootstrap, sensitivity, figures -> `analysis.json`.
