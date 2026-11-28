"""Smallest L>=2 models (d=8) + a 3e10 budget so low-C curves get a left arm. Reuses all earlier runs."""
from common import *
SHAPES = [(8, 2), (8, 3), (12, 2), (16, 2), (24, 2), (32, 2), (40, 2), (48, 2)]
LR_CANDS = {8: (1e-2, 3e-2, 1e-1), 12: (1e-2, 3e-2), 16: (1e-2, 3e-2), 24: (1e-2, 3e-2), 32: (1e-2, 3e-2),
            40: (3e-3, 1e-2), 48: (3e-3, 1e-2)}
BUDGETS = [3e10, 1e11, 3e11, 1e12]
SEEDS = (0, 1, 2); BS = 256; MAX_EPOCHS = 16
res = json.load(open("sweep_v3.json"))
done = {(r["C_target"], r["d"], r["L"], r["lr"], r["seed"]) for r in res}
plan = []
for C in BUDGETS:
    for d, L in SHAPES:
        N = n_params(d, L); T = C / (6 * N)
        if T / (BS * SEQ) < 100 or T > MAX_EPOCHS * EPOCH_TOKENS:
            continue
        plan += [(C, d, L, T, lr, s) for lr in LR_CANDS[d] for s in SEEDS if (C, d, L, lr, s) not in done]
print(f"{len(plan)} new runs planned", flush=True)
t_start = time.time()
for k, (C, d, L, T, lr, seed) in enumerate(plan):
    r = run(d, L, tokens=T, lr=lr, seed=seed, bs=BS); r["C_target"] = C; res.append(r)
    print(f"[{k+1}/{len(plan)}] C={C:.0e} d={d:3d} L={L} N={r['N']:>8,} lr={lr:.0e} s={seed} steps={r['steps']:>6} ep={r['epochs']:.2f} "
          f"eval={r['eval_loss']:.4f} acc={r['acc']:.3f} ({r['secs']:.0f}s, total {(time.time()-t_start)/60:.0f} min)", flush=True)
    json.dump(res, open("sweep.json", "w"))
print("DONE", (time.time() - t_start) / 60, "min")
