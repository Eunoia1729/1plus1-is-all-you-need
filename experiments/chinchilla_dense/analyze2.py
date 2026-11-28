"""IsoFLOP analysis on the L>=2 family. Seeds aggregated by median; parabola fit of log(L - E) vs log N near the minimum."""
import json, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
E0 = json.load(open("floor.json"))["eval_floor"]
out_png = sys.argv[1]; BUDGETS = [3e10, 1e11, 3e11, 1e12, 3e12, 1e13]
R = [r for r in json.load(open("sweep.json")) if r["L"] >= 2 and r["C_target"] in BUDGETS]

groups = {}
for r in R:
    groups.setdefault((r["C_target"], r["N"], r["lr"]), []).append(r)
pts = {}
for (C, N, lr), rs in groups.items():
    v = np.array([r["eval_loss"] for r in rs]); med = float(np.median(v))
    if (C, N) not in pts or med < pts[(C, N)]["med"]:
        pts[(C, N)] = dict(C=C, N=N, lr=lr, med=med, lo=float(v.min()), hi=float(v.max()), vals=v.tolist(),
                           acc=float(np.median([r["acc"] for r in rs])), d=rs[0]["d"], L=rs[0]["L"],
                           tokens=rs[0]["tokens"], epochs=rs[0]["epochs"])

opt = []
print(f"{'C':>7} {'N_opt':>9} {'T_opt':>10} {'T/N':>7} {'L_min':>7} interior  (points)")
for C in BUDGETS:
    P = sorted([p for p in pts.values() if p["C"] == C], key=lambda p: p["N"])
    x = np.log10([p["N"] for p in P]); y = np.log10([p["med"] - E0 for p in P])
    i = int(np.argmin(y)); lo, hi = max(0, i - 2), min(len(P), i + 3)
    a, b, c = np.polyfit(x[lo:hi], y[lo:hi], 2)
    xo = -b / (2 * a) if a > 0 else np.nan
    interior = bool(a > 0 and 0 < i < len(P) - 1 and x[lo] <= xo <= x[hi - 1])
    o = dict(C=C, fit=(a, b, c), rng=(x[lo], x[hi - 1]), interior=interior)
    if interior:
        o.update(N_opt=10**xo, T_opt=C / (6 * 10**xo), L_min=E0 + 10**np.polyval([a, b, c], xo))
        print(f"{C:7.0e} {o['N_opt']:9.3g} {o['T_opt']:10.3g} {o['T_opt']/o['N_opt']:7.1f} {o['L_min']:7.4f} True  "
              + " ".join(f"{p['N']/1e3:.1f}k:{p['med']:.3f}" for p in P))
    else:
        print(f"{C:7.0e}   -- edge minimum at N={P[i]['N']} --  " + " ".join(f"{p['N']/1e3:.1f}k:{p['med']:.3f}" for p in P))
    opt.append(o)
good = [o for o in opt if o["interior"]]
lc = np.log10([o["C"] for o in good])
aN, kN = np.polyfit(lc, np.log10([o["N_opt"] for o in good]), 1)
aT, kT = np.polyfit(lc, np.log10([o["T_opt"] for o in good]), 1)
# bootstrap-free uncertainty: refit leaving one budget out
loo = [np.polyfit(np.delete(lc, k), np.delete(np.log10([o["N_opt"] for o in good]), k), 1)[0] for k in range(len(good))]
print(f"\nApproach 2 ({len(good)} budgets): N_opt ∝ C^{aN:.2f}, T_opt ∝ C^{aT:.2f}  (leave-one-out N exponent range {min(loo):.2f}..{max(loo):.2f})")

# Approach 3: parametric fit, E fixed at the exact floor and E free
NN = np.array([p["N"] for p in pts.values()], float); TT = np.array([p["tokens"] for p in pts.values()], float)
LL = np.array([p["med"] for p in pts.values()])
def fit(E_fixed):
    def res(th):
        E = E_fixed if E_fixed is not None else th[4]
        return np.log(E + np.exp(th[0]) / NN**th[2] + np.exp(th[1]) / TT**th[3]) - np.log(LL)
    best = None
    for al in (0.2, 0.5, 1.0):
        for be in (0.2, 0.5, 1.0):
            x0 = [2.0, 2.0, al, be] + ([] if E_fixed is not None else [1.0])
            lb = [-20, -20, 0.01, 0.01] + ([] if E_fixed is not None else [0.5])
            ub = [40, 40, 3, 3] + ([] if E_fixed is not None else [1.5])
            s = least_squares(res, x0, loss="huber", f_scale=1e-2, bounds=(lb, ub))
            best = s if best is None or s.cost < best.cost else best
    return best.x
th = fit(E0); al, be = th[2], th[3]
thf = fit(None)
print(f"Approach 3 (E fixed {E0:.4f}): alpha={al:.2f} beta={be:.2f} -> N_opt ∝ C^{be/(al+be):.2f}, T_opt ∝ C^{al/(al+be):.2f}")
print(f"Approach 3 (E free): E={thf[4]:.4f} alpha={thf[2]:.2f} beta={thf[3]:.2f} -> N_opt ∝ C^{thf[3]/(thf[2]+thf[3]):.2f}")
json.dump(dict(points=list(pts.values()), opt=[{k: v for k, v in o.items() if k not in ("fit", "rng")} for o in opt],
               approach2=dict(aN=aN, aT=aT, loo=loo), approach3=dict(alpha=al, beta=be, E=E0),
               approach3_free=dict(E=thf[4], alpha=thf[2], beta=thf[3])), open("analysis.json", "w"), indent=1, default=float)

# ---- figure ----
fig, ax = plt.subplots(2, 2, figsize=(14, 10.5))
cmap = plt.get_cmap("plasma"); col = {C: cmap(0.85 * i / (len(BUDGETS) - 1)) for i, C in enumerate(BUDGETS)}
for k, (axx, ylog) in enumerate([(ax[0, 0], False), (ax[0, 1], True)]):
    for o in opt:
        C = o["C"]; P = sorted([p for p in pts.values() if p["C"] == C], key=lambda p: p["N"])
        Ns = [p["N"] for p in P]; ys = [p["med"] - (E0 if ylog else 0) for p in P]
        err = [[p["med"] - p["lo"] for p in P], [p["hi"] - p["med"] for p in P]]
        axx.plot(Ns, ys, "-", color=col[C], alpha=0.35, lw=1)
        axx.errorbar(Ns, ys, yerr=err, fmt="o", color=col[C], capsize=3, ms=5, label=f"C = {C:.0e} FLOPs")
        if o["interior"]:
            xs = np.linspace(o["rng"][0], o["rng"][1], 60); f = 10**np.polyval(o["fit"], xs)
            axx.plot(10**xs, f if ylog else f + E0, "-", color=col[C], lw=2.2)
            axx.plot(o["N_opt"], o["L_min"] - (E0 if ylog else 0), "*", color=col[C], ms=17, mec="k", zorder=5)
    axx.set_xscale("log"); axx.grid(alpha=0.3, which="both"); axx.set_xlabel("Parameters N = 12·L·d²")
    if ylog:
        axx.set_yscale("log"); axx.set_ylabel(f"Eval loss − floor ({E0:.4f})"); axx.set_title("IsoFLOP curves, reducible loss (log scale)")
    else:
        axx.axhline(E0, color="gray", ls=":", label=f"irreducible loss {E0:.4f}")
        axx.set_ylabel("Eval loss (median of 3 seeds; bars = min–max)"); axx.set_title("IsoFLOP curves (★ = fitted optimum)")
        axx.legend(fontsize=8, loc="upper right")
cs = np.array([o["C"] for o in good]); cf = np.logspace(10.3, 13.2, 50)
a2 = ax[1, 0]
a2.loglog(cs, [o["N_opt"] for o in good], "o", color="C0", ms=9, label="N_opt (params)")
a2.loglog(cf, 10**kN * cf**aN, "--", color="C0", label=f"N_opt ∝ C^{aN:.2f}")
a2.loglog(cs, [o["T_opt"] for o in good], "s", color="C1", ms=9, label="T_opt (tokens)")
a2.loglog(cf, 10**kT * cf**aT, "--", color="C1", label=f"T_opt ∝ C^{aT:.2f}")
a2.set_xlabel("Compute C (FLOPs)"); a2.set_title("Compute-optimal allocation"); a2.legend(fontsize=9); a2.grid(alpha=0.3, which="both")
a3 = ax[1, 1]
a3.loglog(cs, [o["L_min"] - E0 for o in good], "o-", color="C2", ms=8)
a3.set_xlabel("Compute C (FLOPs)"); a3.set_ylabel("Min loss − floor"); a3.set_title("Loss frontier (reducible loss at optimum)")
a3.grid(alpha=0.3, which="both")
fig.suptitle("1 + 1 Is All You Need — dense Chinchilla IsoFLOP analysis (L ≥ 2 family, 3 seeds per point)", fontsize=14)
fig.tight_layout(); fig.savefig(out_png, dpi=130); print("saved", out_png)
