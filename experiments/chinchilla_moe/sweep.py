"""IsoFLOP sweep for one model kind (moe | dense) using the notebook implementation through harness.run()."""
import sys, os
from harness import *
KIND = sys.argv[1]
WIDTHS = [8, 12, 16, 20, 24, 28, 32, 40, 48, 64, 80]
BUDGETS = [float(b) for b in os.environ.get('BUDGETS', '1e11,2e11,5e11,1e12,2e12,5e12').split(',')]
LR_CENTER = {8: 2e-2, 12: 2e-2, 16: 2e-2, 20: 1e-2, 24: 1e-2, 28: 1e-2, 32: 1e-2, 40: 5e-3, 48: 5e-3, 64: 5e-3, 80: 5e-3}
L, MAX_EP = 2, float(os.environ.get('MAX_EP', 4))
def prior_n_opt(C):                                  # dense v2 estimate, only to centre the window of widths
    return 9.1e3 * (C / 1e12) ** 0.45
OUT = f"sweep_{KIND}.json"
res = json.load(open(OUT)) if os.path.exists(OUT) else []          # resume: keep finished runs
done = {(r["C_target"], r["d"], r["lr"], r["seed"]) for r in res}
def med(d, C, lr):
    return float(np.median([r["eval_loss"] for r in res if r["d"] == d and r["C_target"] == C and r["lr"] == lr]))
t0 = time.time()
plan = []
for C in BUDGETS:
    for d in WIDTHS:
        fpt = flops_per_token(KIND, d, L); T = C / fpt
        n_active_approx = fpt / 6
        if T / (BS * SEQ) < 100 or T > MAX_EP * EPOCH_TOKENS or not (prior_n_opt(C) / 8 <= n_active_approx <= prior_n_opt(C) * 8):
            continue
        plan.append((C, d))
print(f"{KIND}: {len(plan)} (budget, width) points", flush=True)
for C, d in plan:
    def do(lr, seeds):
        for s in seeds:
            if (C, d, lr, s) in done:
                continue
            r = run(KIND, d, L, C, lr, s); res.append(r); json.dump(res, open(OUT, "w"))
            print(f"{KIND} C={C:.0e} d={d:2d} Nact={r['N_active']:>6} lr={lr:.2e} s={s} ep={r['epochs']:.2f} "
                  f"eval={r['eval_loss']:.5f} acc={r['acc']:.3f} ({r['secs']:.0f}s, {(time.time()-t0)/60:.0f} min)", flush=True)
    lrs = [LR_CENTER[d] * f for f in (0.5, 1, 2, 4)]
    for lr in lrs:
        do(lr, (0, 1, 2))
    for _ in range(2):                                # extend the bracket if the best LR is at an edge
        best = min(lrs, key=lambda x: med(d, C, x))
        if best == lrs[-1]:
            lrs.append(lrs[-1] * 2); do(lrs[-1], (0, 1, 2))
        elif best == lrs[0]:
            lrs.insert(0, lrs[0] / 2); do(lrs[0], (0, 1, 2))
        else:
            break
    do(min(lrs, key=lambda x: med(d, C, x)), (3, 4))
print("DONE", (time.time() - t0) / 60, "min")
