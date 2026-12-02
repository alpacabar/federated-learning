"""[SUPERSEDED — see hfl_dp.py] Post-hoc edge-DP with RDP accounting.

WARNING: this adds noise z*C to the SAVED edge sums, which are n_i-WEIGHTED (H = sum n_i*Delta).
With C set from the unweighted per-device norm (~0.8) while n_i ranges into the thousands, the
noise is ~1000x too small for the eps it claims — so its "eps barely dents the attack" output
is an ARTIFACT, not a result. Correct sensitivity for a weighted sum is max_i n_i * C.
Use hfl_dp.py instead: it trains UNDER DP with uniform weighting (sensitivity = C) and measures
attack success AND utility at the same (eps,delta). Kept here only for the accounting helper.

Original note: Edge-DP with a clip bound + RDP accounting (reviewer D, rigorous accounting).
Extends edge_dp.py: instead of an arbitrary noise-to-signal ratio, we calibrate the
Gaussian noise to a privacy budget. Model: each client update is clipped to L2 norm <= C
(sensitivity C); the edge adds N(0,(z*C)^2) per coordinate to its released sum (noise
multiplier z). With full participation, T rounds compose T-fold. We report, per noise
level, the (eps,delta) from RDP and the resulting attack success.

RDP: Gaussian mech is (a, a/(2 z^2))-RDP; T-fold -> (a, T a/(2 z^2)); convert to (eps,delta)
by minimizing over a>1. Standard (Mironov 2017), no external dependency.

CAVEAT: the saved edge sums are UNCLIPPED, so C is a stated sensitivity proxy
(default = median per-device ||time-avg update||). The matching UTILITY (test acc under DP)
needs a training rerun with clipping -- see hfl.py --clip/--noise_mult (next step).
This script answers 'at what eps does the attack fail?', not the utility cost."""
import argparse, numpy as np
from torchvision import datasets
from model import SmallCNN

def gaussian_eps(z, T, delta):
    if z <= 0: return float("inf")
    a = np.concatenate([np.arange(2, 200), [256, 512, 1024]])
    return float((T * a / (2 * z**2) + np.log(1/delta) / (a - 1)).min())

def fc2_slice():
    m = SmallCNN(); off = 0; idx = {}
    for n, pr in m.named_parameters():
        idx[n] = (off, off+pr.numel(), tuple(pr.shape)); off += pr.numel()
    return idx["fc2.weight"]

def dominant_true(n_dev, alpha, seed):
    from data import dirichlet_split
    tr = datasets.CIFAR10("./data", train=True, download=False)
    lb = np.array(tr.targets); dev = dirichlet_split(lb, n_dev, alpha, seed)
    return np.array([np.bincount(lb[d], minlength=10).argmax() for d in dev])

def dom_pred(vec, wsl):
    w0, w1, ws = wsl; return int(np.linalg.norm(vec[w0:w1].reshape(ws), axis=1).argmax())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", nargs="+", required=True); ap.add_argument("--labels", nargs="+")
    ap.add_argument("--alpha", type=float, default=0.3); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--delta", type=float, default=1e-5); ap.add_argument("--clip", type=float, default=0.0)
    ap.add_argument("--out", default="eps_dp.png")
    args = ap.parse_args(); labels = args.labels or args.logs
    wsl = fc2_slice(); dom = dominant_true(20, args.alpha, args.seed); rng = np.random.default_rng(0)
    zs = [0.0, 0.1, 0.3, 1.0, 3.0, 10.0]
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig,(a1,a2)=plt.subplots(1,2,figsize=(11,4.2))
    for lg, lab in zip(args.logs, labels):
        d = np.load(lg); S=d["edge_sum"]; a=d["membership"]; n_i=d["n_i"]; N,K,T=d["meta"]; tv=d["true_avg"]
        C = args.clip if args.clip>0 else float(np.median(np.linalg.norm(tv,axis=1)))
        A = np.array([(a[t]==e).astype(float)*n_i for t in range(T) for e in range(K)])
        H = np.array([S[t,e] for t in range(T) for e in range(K)])
        eps_list, cos_list, prop_list = [], [], []
        for z in zs:
            Hn = H + rng.normal(scale=z*C, size=H.shape)
            Xh = np.linalg.lstsq(A, Hn, rcond=None)[0]
            cos = np.median((Xh*tv).sum(1)/(np.linalg.norm(Xh,axis=1)*np.linalg.norm(tv,axis=1)+1e-12))
            prop = np.mean([dom_pred(Xh[i], wsl)==dom[i] for i in range(int(N))])
            eps = gaussian_eps(z, int(T), args.delta)
            eps_list.append(eps); cos_list.append(float(cos)); prop_list.append(float(prop))
            print(f"{lab}: z={z:<4} eps={eps:>9.2f}  cos={cos:.2f}  prop={prop:.2f}")
        xe = [min(e, 1e4) for e in eps_list]
        a1.plot(xe, cos_list, "o-", label=lab); a2.plot(xe, prop_list, "o-", label=lab)
        print(f"   (clip C = {C:.3f}, delta = {args.delta}, T = {int(T)})")
    for ax,t,yl in [(a1,"Recovery vs privacy budget","median cosine"),
                    (a2,"Property leakage vs privacy budget","dominant-class acc.")]:
        ax.set_xscale("log"); ax.invert_xaxis()
        ax.set_xlabel("privacy budget eps (smaller = more private)"); ax.set_ylabel(yl)
        ax.set_title(t); ax.grid(alpha=.3); ax.legend(fontsize=8)
    a2.axhline(0.10, ls="--", c="gray", lw=1); a1.set_ylim(-0.05,1.0); a2.set_ylim(0,0.72)
    plt.tight_layout(); plt.savefig(args.out, dpi=130); print("saved", args.out)

if __name__ == "__main__":
    main()
