# 1 + 1 Is All You Need

**Compute-optimal scaling of dense and mixture-of-experts transformers on three-digit addition.**

📄 **Paper:** [1 + 1 Is All You Need](https://eunoia1729.github.io/1plus1-is-all-you-need/paper/) (source: [`docs/paper/index.html`](docs/paper/index.html))

We train small decoder-only transformers, written from scratch in JAX/Flax/Optax, to complete strings like `354+122=476`, and measure Chinchilla-style compute-optimal scaling for a dense model and a mixture-of-experts (MoE) model with 8 experts and top-2 routing. The task has an exactly computable irreducible loss (1.0557 nats/token), so the reducible part of the loss can be measured directly. The study spans about 3,400 training runs on a single laptop GPU.

## Results

| | Dense | MoE (E = 8, k = 2) |
|---|---|---|
| Compute-optimal (active) parameters | **N_opt ∝ C^0.51** (90% CI 0.38–0.70) | **N_opt ∝ C^0.60** (90% CI 0.29–0.80) |
| Tokens per active parameter at the optimum | ~1,000–2,700 | ~1,200–2,200 |
| Compute to reach equal loss | 1.1–1.3× more | baseline |

- Dense scaling is consistent with Chinchilla's even split between parameters and data; MoE follows the same allocation rule in active parameters.
- MoE reaches a given loss with 1.1–1.3× less active compute over most of the range, with balanced routing (busiest expert 14–20% of tokens vs 12.5% ideal).
- Renormalizing the top-k softmax gives the router **zero task gradient at k = 1**; that MoE is 2.1–2.4× worse than dense at equal compute.
- Trustworthy curves required a decayed learning rate with gradient clipping, per-size learning rates, a fixed depth, and 5 seeds per point: runs learn the arithmetic abruptly, and when varies by seed.

![IsoFLOP curves](docs/moe_isoflop_curves.png)

![Dense vs MoE](docs/moe_dense_vs_moe.png)

## Repository

| Path | Contents |
|---|---|
| [`notebooks/transformer_addition_from_scratch.ipynb`](notebooks/transformer_addition_from_scratch.ipynb) | The implementation: data, dense and MoE transformers, load-balancing loss, training and evaluation, with unit tests |
| [`experiments/chinchilla_dense/`](experiments/chinchilla_dense/) | Dense IsoFLOP sweeps, optimizer ablations, repetition test, exact loss floor |
| [`experiments/chinchilla_moe/`](experiments/chinchilla_moe/) | Dense vs MoE sweeps run on the notebook implementation unmodified, plus the k = 1 study |
| [`docs/research-log.md`](docs/research-log.md) | Dated log of every hypothesis, test and result, including ruled-out explanations |
| [`docs/paper/`](docs/paper/) | Paper source |

Every experiment folder has a README with the run order. Raw per-run results (`sweep*.json`) are included, so all figures can be regenerated without retraining.

## Reproducing

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd experiments/chinchilla_moe
python sweep.py moe && python sweep.py dense      # main IsoFLOP grid (~2.5 GPU-hours on an RTX 4060 Laptop)
./extend.sh                                       # extra budgets
python analyze.py out/                            # fits, bootstrap intervals, figures
```

## Future work

- A fused MoE kernel in Pallas (up- and down-projection in one kernel) to beat `jax.lax.ragged_dot` when F > D, so that MoE's compute advantage shows up in wall-clock time.
- A harder, non-saturating task (more digits) to extend the usable compute range beyond 1.5 decades.
