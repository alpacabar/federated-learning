"""Multi-round reconstruction attack. Uses ONLY what the observer sees:
edge_sum (SA outputs), membership, and device weights n_i. Recovers each
device's time-averaged update by least squares, then evaluates against true_avg."""
import argparse, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

def attack(log):
    d = np.load(log); S = d["edge_sum"]; a = d["membership"]; n_i = d["n_i"]; truth = d["true_avg"]
    N, K, T = d["meta"]; curves = {"T": [], "cos_med": [], "cos_min": [], "rank": []}
    for Tw in range(2, T+1):
        rows_A, rows_H = [], []
        for t in range(Tw):
            for e in range(K):
                rows_A.append((a[t] == e).astype(float) * n_i); rows_H.append(S[t, e])
        A = np.array(rows_A); H = np.array(rows_H)
        Xhat = np.linalg.lstsq(A, H, rcond=None)[0]
        cos = (Xhat*truth).sum(1)/(np.linalg.norm(Xhat,axis=1)*np.linalg.norm(truth,axis=1)+1e-12)
        curves["T"].append(Tw); curves["cos_med"].append(np.median(cos))
        curves["cos_min"].append(cos.min()); curves["rank"].append(np.linalg.matrix_rank(A))
    return curves, int(N)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--logs", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+"); ap.add_argument("--out", default="attack.png"); args = ap.parse_args()
    labels = args.labels or args.logs
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for lg, lab in zip(args.logs, labels):
        c, N = attack(lg)
        ax1.plot(c["T"], c["cos_med"], label=lab); ax2.plot(c["T"], c["rank"], label=lab)
        print(f"{lab}: final cos_med={c['cos_med'][-1]:.3f} cos_min={c['cos_min'][-1]:.3f} rank={c['rank'][-1]}/{N}")
    ax1.set(xlabel="rounds observed", ylabel="median cosine(recovered, true avg)", title="Client update recovery", ylim=(-.05,1.02)); ax1.grid(alpha=.3); ax1.legend(fontsize=8)
    ax2.axhline(N, ls="--", c="gray", lw=1); ax2.set(xlabel="rounds observed", ylabel="membership-matrix rank", title="Solvability"); ax2.grid(alpha=.3); ax2.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(args.out, dpi=130); print("saved", args.out)

if __name__ == "__main__":
    main()
