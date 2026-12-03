"""DP-vs-utility curve (section 4.5). For each DP log produced by hfl_dp.py, plot on one
privacy (eps) axis: (i) the property-inference attack success on recovered updates, (ii) the
same on the true updates (oracle), and (iii) model utility (final test acc stored in the log).
The z=0 (no-DP, eps=inf) run is shown as a left-hand reference so the utility/leak CLIFF at the
onset of noise is visible. Reuses the recovery + fc2 readout from property_inference.py; no
retraining."""
import argparse, numpy as np
from property_inference import fc2_slice, dominant_from_vector, dirichlet_dominant, recover

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", nargs="+", required=True)
    ap.add_argument("--alpha", type=float, default=0.3); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="dp_tradeoff.png")
    args = ap.parse_args()
    wsl, bsl, P = fc2_slice()
    rows = []
    for lg in args.logs:
        d = np.load(lg)
        eps = float(d["eps"]); z = float(d["z"]); util = float(d["test_acc"]) if "test_acc" in d else float("nan")
        Xhat, true_avg, N = recover(lg)
        dom, _ = dirichlet_dominant(N, args.alpha, args.seed)
        rec = np.mean([dominant_from_vector(Xhat[i], wsl, bsl)[0] == dom[i] for i in range(N)])
        ora = np.mean([dominant_from_vector(true_avg[i], wsl, bsl)[0] == dom[i] for i in range(N)])
        rows.append((z, eps, rec, ora, util))
        print(f"z={z:<5} eps={eps:8.2f}  attack(recovered)={rec:.2f}  oracle={ora:.2f}  utility(test acc)={util:.3f}")
    rows.sort(key=lambda r: r[1])  # by eps
    z, eps, rec, ora, util = map(np.array, zip(*rows))
    fin = np.isfinite(eps)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.set_xscale("log")
    # place the no-DP (eps=inf) column one decade left of the largest finite eps
    xmax = eps[fin].max() if fin.any() else 100.0
    x_nodp = xmax * 8.0

    def series(xf, yf, y0, style, color, label):
        ax.plot(xf, yf, style, color=color, label=label, zorder=3)
        if not np.isnan(y0):
            ax.plot([x_nodp], [y0], style[0], color=color, ms=9, zorder=4)   # no-DP marker
            ax.plot([x_nodp, xf[0]], [y0, yf[0]], ":", color=color, lw=1.2, alpha=.7, zorder=2)  # cliff connector

    nodp = ~fin  # the z=0 row, if present
    r0 = rec[nodp][0] if nodp.any() else np.nan
    o0 = ora[nodp][0] if nodp.any() else np.nan
    u0 = util[nodp][0] if nodp.any() else np.nan
    series(eps[fin], rec[fin], r0, "o-", "#B4400B", "property leak, recovered (attack)")
    series(eps[fin], ora[fin], o0, "s--", "#5F5E5A", "property leak, true update (oracle)")
    series(eps[fin], util[fin], u0, "^-", "#1C7293", "model utility (test acc)")
    ax.axhline(0.10, ls=":", c="gray", lw=1, label="random leak (1/10)")

    # x axis: more private to the right; no-DP column at the far left with an inf tick
    ax.set_xlim(x_nodp * 2.2, eps[fin].min() / 1.6)
    ticks = sorted(set(np.round(eps[fin]).astype(int))) + [int(x_nodp)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks[:-1]] + [r"$\infty$" + "\n(no DP)"])
    ax.annotate("adding ANY noise\ncollapses utility", xy=(xmax, 0.12), xytext=(x_nodp*1.4, 0.45),
                fontsize=8, ha="center", color="#1C7293",
                arrowprops=dict(arrowstyle="->", color="#1C7293", lw=1))
    ax.set_xlabel("privacy budget  eps  (log scale; lower = more private)")
    ax.set_ylabel("accuracy"); ax.set_ylim(0, 1.0)
    ax.set_title("HFL property-inference leak vs model utility under DP")
    ax.legend(fontsize=8, loc="upper right"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(args.out, dpi=130); print("saved", args.out)

if __name__ == "__main__":
    main()
