"""Downstream property-inference attack: does a RECOVERED update reveal a client's
dominant class? Reuses log_p*.npz (no retraining). The readout uses only the final
linear layer (fc2): the per-class row of the weight update is larger for classes the
client actually trained on. We compare dominant-class inference from the recovered
X_hat vs the true update (oracle) vs a random baseline."""
import argparse, numpy as np
from torchvision import datasets
from model import SmallCNN
import torch

def fc2_slice():
    m = SmallCNN(); off = 0; idx = {}
    for name, p in m.named_parameters():
        idx[name] = (off, off + p.numel(), tuple(p.shape)); off += p.numel()
    return idx["fc2.weight"], idx["fc2.bias"], off

def dominant_from_vector(vec, wsl, bsl):
    w0, w1, wshape = wsl
    W = vec[w0:w1].reshape(wshape)
    score = np.linalg.norm(W, axis=1)
    return int(np.argmax(score)), score

def dirichlet_dominant(n_devices, alpha, seed):
    from data import dirichlet_split
    tr = datasets.CIFAR10("./data", train=True, download=False)
    labels = np.array(tr.targets)
    dev = dirichlet_split(labels, n_devices, alpha, seed)
    hist = np.array([np.bincount(labels[d], minlength=10) for d in dev])
    return hist.argmax(1), hist

def recover(log):
    d = np.load(log); S = d["edge_sum"]; a = d["membership"]; n_i = d["n_i"]
    N, K, T = d["meta"]
    A = np.array([(a[t] == e).astype(float) * n_i for t in range(T) for e in range(K)])
    H = np.array([S[t, e] for t in range(T) for e in range(K)])
    Xhat = np.linalg.lstsq(A, H, rcond=None)[0]
    return Xhat, d["true_avg"], int(N)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", nargs="+", required=True); ap.add_argument("--labels", nargs="+")
    ap.add_argument("--alpha", type=float, default=0.3); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="property_inference.png")
    args = ap.parse_args(); labels = args.labels or args.logs
    wsl, bsl, P = fc2_slice()
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    ps, rec_acc, ora_acc = [], [], []
    for lg, lab in zip(args.logs, labels):
        Xhat, true_avg, N = recover(lg)
        dom, _ = dirichlet_dominant(N, args.alpha, args.seed)
        rec = np.mean([dominant_from_vector(Xhat[i], wsl, bsl)[0] == dom[i] for i in range(N)])
        ora = np.mean([dominant_from_vector(true_avg[i], wsl, bsl)[0] == dom[i] for i in range(N)])
        ps.append(lab); rec_acc.append(rec); ora_acc.append(ora)
        print(f"{lab}: dominant-class acc  recovered={rec:.2f}  oracle(true update)={ora:.2f}  random=0.10")
    x = np.arange(len(ps)); w = 0.35
    plt.figure(figsize=(7, 4.2))
    plt.bar(x - w/2, ora_acc, w, label="from true update (oracle)", color="#5F5E5A")
    plt.bar(x + w/2, rec_acc, w, label="from recovered update (attack)", color="#B4400B")
    plt.axhline(0.10, ls="--", c="gray", lw=1, label="random (1/10)")
    plt.xticks(x, ps); plt.ylim(0, 1.0); plt.ylabel("dominant-class inference accuracy")
    plt.title("Property inference from recovered updates (CIFAR-10 non-IID)")
    plt.legend(fontsize=8); plt.grid(axis="y", alpha=.3); plt.tight_layout()
    plt.savefig(args.out, dpi=130); print("saved", args.out)

if __name__ == "__main__":
    main()
