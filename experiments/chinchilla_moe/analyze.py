"""Dense vs MoE IsoFLOP analysis (Chinchilla approach 2) from sweep_moe.json / sweep_dense.json."""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
E0 = json.load(open("floor.json"))["eval_floor"]
OUTDIR = sys.argv[1] if len(sys.argv) > 1 else "."
rng = np.random.default_rng(0)
KINDS = [k for k in ("moe", "dense") if os.path.exists(f"sweep_{k}.json")]
RAW = {k: json.load(open(f"sweep_{k}.json")) for k in KINDS}
BUDGETS = sorted({r["C_target"] for k in KINDS for r in RAW[k]})
COLK = {"moe": "C3", "dense": "C0"}

def groups(R):
    g = {}
    for r in R:
        g.setdefault((r["C_target"], r["d"]), {}).setdefault(r["lr"], []).append(r)
    return g

def points(R, stat="median", resample=False, nkey="N_active"):
    pts = []
    for (C, d), by_lr in groups(R).items():
        def vals(rs, seeds):
            v = np.array([r["eval_loss"] for r in rs if r["seed"] in seeds])
            return rng.choice(v, len(v)) if (resample and len(v)) else v
        lr = min(by_lr, key=lambda lr: np.median(vals(by_lr[lr], (0, 1, 2))))
        rs = by_lr[lr]; v = vals(rs, (0, 1, 2, 3, 4))
        pts.append(dict(C=C, d=d, N=rs[0][nkey], N_total=rs[0]["N_total"], N_active=rs[0]["N_active"],
                        C_exact=rs[0]["C"], tokens=rs[0]["tokens"], lr=lr, lr_edge=lr in (min(by_lr), max(by_lr)),
                        val=float(np.median(v) if stat == "median" else np.mean(v)), lo=float(v.min()), hi=float(v.max()),
                        vals=v.tolist(), acc=float(np.median([r["acc"] for r in rs])),
                        stuck=float(np.mean(np.array([r["eval_loss"] for r in rs]) - E0 > 4 * (np.median(v) - E0) + 0.02)),
                        aux=float(np.median([np.mean(r["aux_end"]) for r in rs])) if rs[0]["aux_end"] else np.nan,
                        maxshare=float(np.median([np.max(r["expert_fracs"]) for r in rs])) if rs[0]["expert_fracs"] else np.nan,
                        epochs=rs[0]["epochs"]))
    return pts

def fit(pts, window=5, space="logred", drop=()):
    opt = []
    for C in BUDGETS:
        if C in drop:
            continue
        P = sorted([p for p in pts if p["C"] == C], key=lambda p: p["N"])
        if len(P) < 3:
            continue
        x = np.log10([p["N"] for p in P])
        y = np.log10([max(p["val"] - E0, 1e-5) for p in P]) if space == "logred" else np.array([p["val"] for p in P])
        i = int(np.argmin(y)); h = window // 2; lo, hi = max(0, i - h), min(len(P), i + h + 1)
        if hi - lo < 3:
            continue
        a, b, c = np.polyfit(x[lo:hi], y[lo:hi], 2)
        xo = -b / (2 * a) if a > 0 else np.nan
        interior = bool(a > 0 and 0 < i < len(P) - 1 and x[lo] <= xo <= x[hi - 1])
        Cx = float(np.exp(np.interp(xo, x, np.log([p["C_exact"] for p in P])))) if interior else C
        Lmin = (E0 + 10**np.polyval([a, b, c], xo)) if (interior and space == "logred") else np.nan
        opt.append(dict(C=C, C_exact=Cx, interior=interior, N_opt=10**xo if interior else np.nan, fit=(a, b, c),
                        rng=(x[lo], x[hi - 1]), L_min=Lmin, L_obs=float(min(p["val"] for p in P)),
                        acc_best=float(P[i]["acc"])))
    good = [o for o in opt if o["interior"]]
    slope = np.polyfit(np.log10([o["C_exact"] for o in good]), np.log10([o["N_opt"] for o in good]), 1)[0] if len(good) >= 3 else np.nan
    return opt, slope

summary = {}
for kind in KINDS:
    R = RAW[kind]; pts = points(R); opt, aN = fit(pts)
    print(f"\n===== {kind.upper()} ({len(R)} runs) =====")
    print(f"{'C':>7} {'N_act_opt':>9} {'T/N':>6} {'red.loss':>9} {'obs.min':>8} {'acc':>5}  points (N_active:median, * = LR at bracket edge)")
    for o in opt:
        P = sorted([p for p in pts if p["C"] == o["C"]], key=lambda p: p["N"])
        row = " ".join(f"{p['N']/1e3:.1f}k:{p['val']:.4f}{'*' if p['lr_edge'] else ''}" for p in P)
        if o["interior"]:
            T = o["C_exact"] / (6 * o["N_opt"])
            print(f"{o['C']:7.2g} {o['N_opt']:9.0f} {T/o['N_opt']:6.0f} {o['L_min']-E0:9.5f} {o['L_obs']:8.4f} {o['acc_best']:5.3f}  {row}")
        else:
            print(f"{o['C']:7.2g}   -- not interior --              {o['L_obs']:8.4f} {o['acc_best']:5.3f}  {row}")
    sens = {"mean": fit(points(R, "mean"))[1], "window 3": fit(pts, 3)[1], "window 7": fit(pts, 7)[1],
            "raw loss": fit(pts, space="raw")[1], "x = N_total": fit(points(R, nkey="N_total"))[1]}
    for C in BUDGETS:
        sens[f"drop {C:.2g}"] = fit(pts, drop=(C,))[1]
    boot = np.array([s for s in (fit(points(R, resample=True))[1] for _ in range(500)) if np.isfinite(s)])
    print(f"N_opt(active) ∝ C^{aN:.3f}; bootstrap {len(boot)}/500 valid, 90% CI {np.percentile(boot,5):.3f}..{np.percentile(boot,95):.3f}")
    print("sensitivity: " + ", ".join(f"{k} {v:.2f}" for k, v in sens.items() if np.isfinite(v)))
    summary[kind] = dict(pts=pts, opt=opt, aN=aN, boot=boot, sens=sens)

# ---------- figure 1: IsoFLOP curves per kind ----------
cmap = plt.get_cmap("plasma"); colC = {C: cmap(0.85 * i / max(1, len(BUDGETS) - 1)) for i, C in enumerate(BUDGETS)}
fig, ax = plt.subplots(len(KINDS), 2, figsize=(15, 5.5 * len(KINDS)), squeeze=False)
for row, kind in enumerate(KINDS):
    S = summary[kind]
    for col, ylog in ((0, False), (1, True)):
        a = ax[row, col]
        for o in S["opt"]:
            P = sorted([p for p in S["pts"] if p["C"] == o["C"]], key=lambda p: p["N"])
            Ns = [p["N"] for p in P]; ys = [p["val"] - (E0 if ylog else 0) for p in P]
            a.plot(Ns, ys, "-", color=colC[o["C"]], alpha=0.35, lw=1)
            a.errorbar(Ns, ys, yerr=[[p["val"] - p["lo"] for p in P], [p["hi"] - p["val"] for p in P]], fmt="o",
                       color=colC[o["C"]], capsize=3, ms=5, label=f"C = {o['C']:.2g}" + ("" if o["interior"] else " (no interior min)"))
            if o["interior"]:
                xs = np.linspace(*o["rng"], 60); f = 10**np.polyval(o["fit"], xs)
                a.plot(10**xs, f if ylog else f + E0, "-", color=colC[o["C"]], lw=2.2)
                a.plot(o["N_opt"], o["L_min"] - (E0 if ylog else 0), "*", color=colC[o["C"]], ms=16, mec="k", zorder=5)
        a.set_xscale("log"); a.grid(alpha=0.3, which="both"); a.set_xlabel("Active parameters N_active")
        if ylog:
            a.set_yscale("log"); a.set_ylabel(f"Eval loss − floor ({E0:.4f})"); a.set_title(f"{kind.upper()}: reducible loss (log)")
        else:
            a.axhline(E0, color="gray", ls=":"); a.set_ylabel("Eval loss (median of 5 seeds; bars = min–max)")
            a.set_title(f"{kind.upper()}: IsoFLOP curves (★ = fitted optimum)"); a.legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUTDIR}/isoflop_curves.png", dpi=120)

# ---------- figure 2: dense vs MoE comparison ----------
fig, ax = plt.subplots(2, 2, figsize=(15, 11))
for kind in KINDS:
    S = summary[kind]; good = [o for o in S["opt"] if o["interior"]]; c = COLK[kind]
    if len(good) >= 2:
        cs = np.array([o["C_exact"] for o in good]); ns = np.array([o["N_opt"] for o in good])
        k_ = np.polyfit(np.log10(cs), np.log10(ns), 1); cf = np.logspace(np.log10(cs.min()), np.log10(cs.max()), 20)
        ci = f" (90% CI {np.percentile(S['boot'],5):.2f}–{np.percentile(S['boot'],95):.2f})" if len(S["boot"]) else ""
        ax[0, 0].loglog(cs, ns, "o", color=c, ms=8); ax[0, 0].loglog(cf, 10**k_[1] * cf**k_[0], "-", color=c, label=f"{kind}: N_opt ∝ C^{k_[0]:.2f}{ci}")
        ax[0, 1].loglog(cs, cs / (6 * ns), "s", color=c, ms=8, label=f"{kind}: T_opt = C/6N_opt")
    obs = [(o["C"], o["L_obs"] - E0) for o in S["opt"]]
    ax[1, 0].loglog(*zip(*obs), "o-", color=c, label=f"{kind}: best observed (median) reducible loss")
    ax[1, 1].semilogx([o["C"] for o in S["opt"]], [o["acc_best"] for o in S["opt"]], "o-", color=c, label=kind)
ax[0, 0].set_title("Compute-optimal ACTIVE parameters"); ax[0, 0].set_xlabel("Active compute C (FLOPs)")
ax[0, 1].set_title("Compute-optimal tokens"); ax[0, 1].set_xlabel("Active compute C (FLOPs)")
ax[1, 0].set_title("Loss frontier: best reducible loss per budget"); ax[1, 0].set_xlabel("Active compute C (FLOPs)")
ax[1, 1].set_title("Exact-match accuracy of the best model per budget"); ax[1, 1].set_xlabel("Active compute C (FLOPs)"); ax[1, 1].set_ylim(0, 1.02)
for a in ax.flat:
    a.grid(alpha=0.3, which="both"); a.legend(fontsize=9)
fig.suptitle("Dense vs MoE (E=8, k=2): compute-optimal scaling, notebook implementation", fontsize=13)
fig.tight_layout(); fig.savefig(f"{OUTDIR}/dense_vs_moe.png", dpi=120)

# ---------- figure 3: diagnostics ----------
fig, ax = plt.subplots(1, 3, figsize=(19, 5.5))
for kind in KINDS:
    S = summary[kind]; c = COLK[kind]
    ds = sorted({p["d"] for p in S["pts"]})
    ax[0].semilogy([p["d"] for p in S["pts"]], [p["lr"] for p in S["pts"]], "o", color=c, alpha=0.6, label=f"{kind}: chosen peak LR")
    stuck = {d: np.mean([np.mean(np.array(p["vals"]) - E0 > 2 * (p["val"] - E0) + 0.02) for p in S["pts"] if p["d"] == d]) for d in ds}
    ax[1].plot(ds, [stuck[d] for d in ds], "o-", color=c, label=f"{kind}: fraction of seeds far above the median")
if "moe" in summary:
    P = summary["moe"]["pts"]
    sc = ax[2].scatter([p["N"] for p in P], [p["maxshare"] for p in P], c=np.log10([p["C"] for p in P]), cmap="plasma")
    ax[2].axhline(1 / 8, color="gray", ls=":", label="perfect balance (1/8)"); ax[2].axhline(2 / 8, color="gray", ls="--", label="2x overloaded")
    plt.colorbar(sc, ax=ax[2], label="log10 C")
    ax[2].set_xscale("log"); ax[2].set_xlabel("N_active"); ax[2].set_ylabel("largest expert share (median over seeds)")
    ax[2].set_title("MoE routing balance at end of training")
ax[0].set_xlabel("width d"); ax[0].set_title("Peak LR selected per point")
ax[1].set_xlabel("width d"); ax[1].set_title("How often training gets 'stuck' (bimodality)")
for a in ax:
    a.grid(alpha=0.3, which="both"); a.legend(fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUTDIR}/diagnostics.png", dpi=120)
json.dump({k: dict(aN=v["aN"], boot=[float(np.percentile(v["boot"], q)) for q in (5, 50, 95)] if len(v["boot"]) else None,
                   sens=v["sens"], opt=[{kk: vv for kk, vv in o.items() if kk not in ("fit", "rng")} for o in v["opt"]],
                   pts=v["pts"]) for k, v in summary.items()}, open(f"{OUTDIR}/analysis.json", "w"), indent=1, default=float)
print("saved figures to", OUTDIR)
