"""MoE with k=1 (notebook implementation, only k changed) at budgets/widths near the optimum; same LR/seed protocol."""
from harness import *
import os
K, E, L = 1, 8, 2
BUDGETS = [5e11, 1e12, 2e12]
WIDTHS = [12, 16, 20, 24, 28, 32, 40]
LR_CENTER = {12: 2e-2, 16: 2e-2, 20: 1e-2, 24: 1e-2, 28: 1e-2, 32: 1e-2, 40: 5e-3}
OUT = "sweep_moe_k1.json"
res = json.load(open(OUT)) if os.path.exists(OUT) else []
done = {(r["C_target"], r["d"], r["lr"], r["seed"]) for r in res}
def med(d, C, lr):
    return float(np.median([r["eval_loss"] for r in res if r["d"] == d and r["C_target"] == C and r["lr"] == lr]))
t0 = time.time()
for C in BUDGETS:
    for d in WIDTHS:
        T = C / flops_per_token("moe", d, L, E, K)
        if T / (BS * SEQ) < 100 or T > 6 * EPOCH_TOKENS:
            continue
        def do(lr, seeds):
            for s in seeds:
                if (C, d, lr, s) in done:
                    continue
                r = run("moe", d, L, C, lr, s, E=E, k=K); res.append(r); json.dump(res, open(OUT, "w"))
                print(f"k=1 C={C:.2g} d={d:2d} Nact={r['N_active']:>6} lr={lr:.1e} s={s} ep={r['epochs']:.2f} "
                      f"eval={r['eval_loss']:.5f} acc={r['acc']:.3f} ({r['secs']:.0f}s, {(time.time()-t0)/60:.0f} min)", flush=True)
        lrs = [LR_CENTER[d] * f for f in (0.5, 1, 2)]
        for lr in lrs:
            do(lr, (0, 1, 2))
        best = min(lrs, key=lambda x: med(d, C, x))
        if best == lrs[-1]:
            lrs.append(lrs[-1] * 2); do(lrs[-1], (0, 1, 2))
        elif best == lrs[0]:
            lrs.insert(0, lrs[0] / 2); do(lrs[0], (0, 1, 2))
        do(min(lrs, key=lambda x: med(d, C, x)), (3, 4))
print("DONE", (time.time() - t0) / 60, "min")
