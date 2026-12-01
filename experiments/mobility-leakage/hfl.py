"""Hierarchical FedAvg (cloud-edge-device) with client mobility.
Secure aggregation is modelled as: the observer sees, per round per edge, only the
weighted SUM of device updates in that edge (not individual updates), plus the
membership and the device weights. Individual updates are saved ONLY to disk for
later attack evaluation (ground truth); the attack itself never reads them."""
import argparse, numpy as np, torch
from torch.utils.data import DataLoader, Subset
from data import load_cifar10, dirichlet_split
from model import SmallCNN, flat_params, set_flat_params

def local_train(model, loader, lr, epochs, device):
    model.train(); opt = torch.optim.SGD(model.parameters(), lr=lr)
    lossf = torch.nn.CrossEntropyLoss()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(); lossf(model(xb), yb).backward(); opt.step()
    return flat_params(model)

def mobility(T, N, K, p, seed):
    rng = np.random.default_rng(seed); a = np.empty((T, N), int); a[0] = np.arange(N) % K
    for t in range(1, T):
        a[t] = a[t-1]; mv = rng.random(N) < p
        a[t, mv] = (a[t-1, mv] + rng.integers(1, K, mv.sum())) % K
    return a

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--devices", type=int, default=20); ap.add_argument("--edges", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=80); ap.add_argument("--move_prob", type=float, default=0.1)
    ap.add_argument("--alpha", type=float, default=0.3); ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--local_epochs", type=int, default=1); ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="log.npz")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"; print("device:", device, args)

    tr, te = load_cifar10()
    dev_idx = dirichlet_split(tr.targets, args.devices, args.alpha, args.seed)
    n_i = np.array([len(v) for v in dev_idx], float); print("device counts:", n_i.astype(int))
    loaders = [DataLoader(Subset(tr, v.tolist()), batch_size=args.batch, shuffle=True) for v in dev_idx]
    a = mobility(args.rounds, args.devices, args.edges, args.move_prob, args.seed)

    gmodel = SmallCNN().to(device); lmodel = SmallCNN().to(device)
    P = flat_params(gmodel).numel(); print("param dim P =", P)
    w = flat_params(gmodel).detach().cpu().clone()   # canonical weights kept on CPU
    T, N, K = args.rounds, args.devices, args.edges
    edge_sum = np.zeros((T, K, P), np.float32)      # observer sees this (SA output)
    true_accum = torch.zeros(N, P)                   # running sum of true updates (eval only)
    teloader = DataLoader(te, batch_size=256)

    for t in range(T):
        set_flat_params(gmodel, w); upd = torch.zeros(N, P)
        for i in range(N):
            set_flat_params(lmodel, w)
            wi = local_train(lmodel, loaders[i], args.lr, args.local_epochs, device)
            upd[i] = wi.detach().cpu() - w
        true_accum += upd
        for e in range(K):
            m = torch.tensor((a[t] == e), dtype=torch.float32) * torch.tensor(n_i, dtype=torch.float32)
            edge_sum[t, e] = (m[:, None] * upd).sum(0).numpy()
        w = w + (torch.tensor(n_i, dtype=torch.float32)[:, None] * upd).sum(0) / n_i.sum()
        if (t+1) % 10 == 0:
            set_flat_params(gmodel, w); gmodel.eval(); correct = tot = 0
            with torch.no_grad():
                for xb, yb in teloader:
                    correct += (gmodel(xb.to(device)).argmax(1).cpu() == yb).sum().item(); tot += len(yb)
            print(f"round {t+1}: test acc {correct/tot:.3f}")

    np.savez_compressed(args.out, edge_sum=edge_sum, membership=a, n_i=n_i,
                        true_avg=(true_accum/T).numpy().astype(np.float32),
                        meta=np.array([N, K, T]))
    print("saved", args.out)

if __name__ == "__main__":
    main()
