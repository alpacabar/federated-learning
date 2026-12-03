"""DP-vs-utility curve (section 4.5). For each DP log produced by hfl_dp.py, plot on one
privacy (eps) axis: (i) the property-inference attack success on recovered updates, (ii) the
same on the true updates (oracle), and (iii) model utility (final test acc stored in the log).
This shows whether there is an eps window where the leak is already dead but the model is still
useful. Reuses the recovery + fc2 readout from property_inference.py; no retraining."""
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
    # finite eps only for the log axis; z=0 (eps=inf) handled as a right-hand reference if present
    fin = np.isfinite(eps)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.set_xscale("log")
    ax.plot(eps[fin], rec[fin], "o-", color="#B4400B", label="property leak, recovered (attack)")
    ax.plot(eps[fin], ora[fin], "s--", color="#5F5E5A", label="property leak, true update (oracle)")
    ax.plot(eps[fin], util[fin], "^-", color="#1C7293", label="model utility (test acc)")
    ax.axhline(0.10, ls=":", c="gray", lw=1, label="random leak (1/10)")
    ax.set_xlabel("privacy budget  eps  (log scale; lower = more private)")
    ax.set_ylabel("accuracy"); ax.set_ylim(0, 1.0)
    ax.invert_xaxis()  # more private on the right
    ax.set_title("HFL property-inference leak vs model utility under DP")
    ax.legend(fontsize=8, loc="center left"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(args.out, dpi=130); print("saved", args.out)

if __name__ == "__main__":
    main()
