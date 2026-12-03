"""DP training variant: clip + calibrated Gaussian noise during edge aggregation, so we can
measure BOTH utility (test acc) and attack success at the same (eps,delta). Uniform weighting
(each client weight 1) so one client's L2 sensitivity to its edge sum is exactly the clip C,
and edge noise N(0,(z*C)^2) per coordinate gives noise multiplier z. Full participation ->
T-fold RDP composition (see eps of z with dp_eps())."""
import argparse, numpy as np, torch
from torch.utils.data import DataLoader, Subset
from data import load_cifar10, dirichlet_split
from model import SmallCNN, flat_params, set_flat_params

def dp_eps(z, T, delta=1e-5):
    if z <= 0: return float("inf")
    a = np.concatenate([np.arange(2, 200), [256, 512, 1024]])
    return float((T * a / (2 * z**2) + np.log(1/delta) / (a - 1)).min())

def local_train(model, loader, lr, epochs, device):
    model.train(); opt = torch.optim.SGD(model.parameters(), lr=lr); lf = torch.nn.CrossEntropyLoss()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device); opt.zero_grad(); lf(model(xb), yb).backward(); opt.step()
    return flat_params(model)

def mobility(T, N, K, p, seed):
    rng = np.random.default_rng(seed); a = np.empty((T, N), int); a[0] = np.arange(N) % K
    for t in range(1, T):
        a[t] = a[t-1]; mv = rng.random(N) < p; a[t, mv] = (a[t-1, mv] + rng.integers(1, K, mv.sum())) % K
    return a

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--devices", type=int, default=20); ap.add_argument("--edges", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=80); ap.add_argument("--move_prob", type=float, default=0.3)
    ap.add_argument("--alpha", type=float, default=0.3); ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--local_epochs", type=int, default=1); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--clip", type=float, default=2.0); ap.add_argument("--noise_mult", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="log_dp.npz")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", dev, "| eps =", f"{dp_eps(args.noise_mult, args.rounds):.2f}" if args.noise_mult>0 else "inf", args)
    tr, te = load_cifar10()
    di = dirichlet_split(tr.targets, args.devices, args.alpha, args.seed)
    loaders = [DataLoader(Subset(tr, v.tolist()), batch_size=args.batch, shuffle=True) for v in di]
    a = mobility(args.rounds, args.devices, args.edges, args.move_prob, args.seed)
    gm = SmallCNN().to(dev); lm = SmallCNN().to(dev); P = flat_params(gm).numel(); print("P =", P)
    w = flat_params(gm).detach().cpu().clone(); C = args.clip; z = args.noise_mult
    T, N, K = args.rounds, args.devices, args.edges
    edge_sum = np.zeros((T, K, P), np.float32); true_acc = torch.zeros(N, P)
    teloader = DataLoader(te, batch_size=256); rng = np.random.default_rng(args.seed + 1); clip_frac = []
    last_acc = 0.0
    for t in range(T):
        set_flat_params(gm, w); upd = torch.zeros(N, P)
        for i in range(N):
            set_flat_params(lm, w); d = local_train(lm, loaders[i], args.lr, args.local_epochs, dev).detach().cpu() - w
            nrm = d.norm().item(); clip_frac.append(nrm > C)
            upd[i] = d * min(1.0, C / (nrm + 1e-12))
        true_acc += upd
        for e in range(K):
            mem = np.where(a[t] == e)[0]
            s = upd[mem].sum(0).numpy() if len(mem) else np.zeros(P, np.float32)
            if z > 0: s = s + rng.normal(scale=z * C, size=P)
            edge_sum[t, e] = s
        w = w + torch.tensor(np.stack([edge_sum[t, e] for e in range(K)]).sum(0)) / N
        if (t+1) % 10 == 0:
            set_flat_params(gm, w); gm.eval(); cor = tot = 0
            with torch.no_grad():
                for xb, yb in teloader:
                    cor += (gm(xb.to(dev)).argmax(1).cpu() == yb).sum().item(); tot += len(yb)
            last_acc = cor / tot; print(f"round {t+1}: test acc {last_acc:.3f}")
    np.savez_compressed(args.out, edge_sum=edge_sum, membership=a, n_i=np.ones(N),
                        true_avg=(true_acc/T).numpy().astype(np.float32), meta=np.array([N, K, T]),
                        z=z, C=C, eps=dp_eps(z, T), test_acc=last_acc)
    print(f"saved {args.out}  (clip fraction={np.mean(clip_frac):.2f}, eps={dp_eps(z,T):.2f}, test acc={last_acc:.3f})")

if __name__ == "__main__":
    main()
