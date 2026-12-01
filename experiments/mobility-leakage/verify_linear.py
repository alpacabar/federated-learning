import numpy as np
rng = np.random.default_rng(1)

d = np.load("cifar_subset.npz"); X = d["X"].reshape(len(d["X"]), -1).astype(np.float64)/255.0; y = d["y"]
X = (X - X.mean(0)) / (X.std(0) + 1e-6)
C = 10; D = X.shape[1]; P = D*C + C

def softmax(z): z = z - z.max(1, keepdims=True); e = np.exp(z); return e/e.sum(1, keepdims=True)
def unpack(w): return w[:D*C].reshape(D, C), w[D*C:]
def grad(w, Xb, yb):
    W, b = unpack(w); pr = softmax(Xb@W + b); pr[np.arange(len(yb)), yb] -= 1; pr /= len(yb)
    return np.concatenate([(Xb.T@pr).ravel(), pr.sum(0)])

# ---- non-IID (Dirichlet) split across N devices ----
N, K = 20, 4
alpha = 0.3
idx_by_c = [np.where(y==c)[0] for c in range(C)]
dev_idx = [[] for _ in range(N)]
for c in range(C):
    pr = rng.dirichlet([alpha]*N); cnt = (pr*len(idx_by_c[c])).astype(int)
    sh = rng.permutation(idx_by_c[c]); s=0
    for i in range(N):
        dev_idx[i] += list(sh[s:s+cnt[i]]); s+=cnt[i]
dev_idx = [np.array(v) for v in dev_idx]
n_i = np.array([len(v) for v in dev_idx], float)
print("device sample counts:", n_i.astype(int), " total", int(n_i.sum()))

def assign(T, p):
    a = np.empty((T,N),int); a[0]=np.arange(N)%K
    for t in range(1,T):
        a[t]=a[t-1]; mv=rng.random(N)<p; a[t,mv]=(a[t-1,mv]+rng.integers(1,K,mv.sum()))%K
    return a

def run(T=60, p=0.1, lr=0.5, local_epochs=1, frozen=False):
    a = assign(T,p)
    w = np.zeros(P)
    Deltas = np.zeros((T,N,P))         # true per-device updates each round
    rows_A=[]; rows_H=[]
    frozen_delta=None
    for t in range(T):
        upd=np.zeros((N,P))
        for i in range(N):
            wi=w.copy()
            for _ in range(local_epochs):
                g=grad(wi, X[dev_idx[i]], y[dev_idx[i]]); wi=wi-lr*g
            upd[i]=wi-w
        if frozen:
            if frozen_delta is None: frozen_delta=upd.copy()
            upd=frozen_delta
        Deltas[t]=upd
        # edge sums (weighted by n_i) that the observer sees this round
        for e in range(K):
            m=(a[t]==e).astype(float)*n_i
            rows_A.append(m); rows_H.append((m[:,None]*upd).sum(0))
        # cloud FedAvg global update
        w = w + (n_i[:,None]*upd).sum(0)/n_i.sum()
    A=np.array(rows_A); H=np.array(rows_H)
    # attacker: assume per-device update constant over window -> least squares
    Xhat=np.linalg.lstsq(A,H,rcond=None)[0]        # N x P  (recovered weighted? no—A has n_i, so Xhat ~ per-device update)
    truth=Deltas.mean(0)                             # time-averaged true update per device
    cos=(Xhat*truth).sum(1)/(np.linalg.norm(Xhat,axis=1)*np.linalg.norm(truth,axis=1)+1e-12)
    rank=np.linalg.matrix_rank(A)
    # relative magnitude of drift: how much Delta moves vs its size
    drift=np.linalg.norm(Deltas-Deltas.mean(0),axis=2).mean()/ (np.linalg.norm(Deltas,axis=2).mean()+1e-12)
    return rank, np.median(cos), cos.min(), drift

print("\n== real FedAvg (CIFAR-10 non-IID, Dirichlet a=0.3) ==")
print(f"{'p':>5} {'T':>4} {'rank/N':>8} {'cos_med':>8} {'cos_min':>8} {'drift':>7}")
for p in [0.0, 0.05, 0.1, 0.3]:
    for T in [40, 80]:
        rank,cm,cmin,dr=run(T=T,p=p)
        print(f"{p:>5} {T:>4} {rank:>3}/{N:<4} {cm:>8.3f} {cmin:>8.3f} {dr:>7.3f}")

print("\n== control: frozen updates (no drift), p=0.1 ==")
for T in [40,80]:
    rank,cm,cmin,dr=run(T=T,p=0.1,frozen=True)
    print(f"  T={T}: rank {rank}/{N}, cos_med {cm:.3f}, cos_min {cmin:.3f}, drift {dr:.3f}")
