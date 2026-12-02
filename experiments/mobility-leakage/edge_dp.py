"""Defense test (reviewer D): edge-level (aggregate) DP vs the known-A least-squares attack.
Adds Gaussian noise to each released edge sum (H -> H + E) and re-runs recovery + property
inference. No retraining -- reuses log_p*.npz. Noise is swept as a noise-to-signal ratio
(NSR = noise std / RMS of the edge-sum entries); formal (eps,delta) calibration via a clip
bound is the next refinement. Expectation (Yu et al.): local DP leaves structure intact,
aggregate DP breaks EXACT recovery but a noise-tolerant attack still recovers partially --
so we report the curve, not a single '0%'."""
import argparse, numpy as np
from torchvision import datasets
from model import SmallCNN

def fc2_slice():
    m = SmallCNN(); off = 0; idx = {}
    for name, pr in m.named_parameters():
        idx[name] = (off, off + pr.numel(), tuple(pr.shape)); off += pr.numel()
    return idx["fc2.weight"]

def dominant_true(n_dev, alpha, seed):
    from data import dirichlet_split
    tr = datasets.CIFAR10("./data", train=True, download=False)
    labels = np.array(tr.targets); dev = dirichlet_split(labels, n_dev, alpha, seed)
    return np.array([np.bincount(labels[d], minlength=10).argmax() for d in dev])

def dominant_pred(vec, wsl):
    w0, w1, wsh = wsl; return int(np.linalg.norm(vec[w0:w1].reshape(wsh), axis=1).argmax())

def run(log, nsr_list, wsl, dom, rng):
    d = np.load(log); S = d["edge_sum"]; a = d["membership"]; n_i = d["n_i"]; N, K, T = d["meta"]
    A = np.array([(a[t] == e).astype(float) * n_i for t in range(T) for e in range(K)])
    H = np.array([S[t, e] for t in range(T) for e in range(K)])
    rms = np.sqrt((H**2).mean())
    cos_curve, prop_curve = [], []
    for nsr in nsr_list:
        Hn = H + rng.normal(scale=nsr*rms, size=H.shape)
        Xh = np.linalg.lstsq(A, Hn, rcond=None)[0]
        tv = d["true_avg"]
        cos = (Xh*tv).sum(1)/(np.linalg.norm(Xh,axis=1)*np.linalg.norm(tv,axis=1)+1e-12)
        prop = np.mean([dominant_pred(Xh[i], wsl) == dom[i] for i in range(int(N))])
        cos_curve.append(float(np.median(cos))); prop_curve.append(float(prop))
    return cos_curve, prop_curve

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", nargs="+", required=True); ap.add_argument("--labels", nargs="+")
    ap.add_argument("--alpha", type=float, default=0.3); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="edge_dp.png")
    args = ap.parse_args(); labels = args.labels or args.logs
    nsr = [0.0, 0.01, 0.03, 0.1, 0.3, 1.0]
    wsl = fc2_slice(); dom = dominant_true(20, args.alpha, args.seed); rng = np.random.default_rng(0)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig,(a1,a2)=plt.subplots(1,2,figsize=(11,4.2))
    for lg,lab in zip(args.logs,labels):
        c,pr = run(lg,nsr,wsl,dom,rng)
        a1.plot(nsr,c,"o-",label=lab); a2.plot(nsr,pr,"o-",label=lab)
        print(f"{lab}: cosine {['%.2f'%v for v in c]}")
        print(f"{lab}: prop   {['%.2f'%v for v in pr]}")
    a1.set_xscale("symlog",linthresh=0.01); a1.set_xlabel("edge-noise / signal (NSR)"); a1.set_ylabel("median cosine")
    a1.set_title("Edge-DP vs recovery"); a1.grid(alpha=.3); a1.legend(fontsize=8); a1.set_ylim(-0.05,1.0)
    a2.axhline(0.10,ls="--",c="gray",lw=1,label="random"); a2.set_xscale("symlog",linthresh=0.01)
    a2.set_xlabel("edge-noise / signal (NSR)"); a2.set_ylabel("dominant-class inference acc.")
    a2.set_title("Edge-DP vs property leakage"); a2.grid(alpha=.3); a2.legend(fontsize=8); a2.set_ylim(0,0.72)
    plt.tight_layout(); plt.savefig(args.out,dpi=130); print("saved",args.out)

if __name__ == "__main__":
    main()
