import numpy as np
from itertools import permutations
try:
    from scipy.optimize import linear_sum_assignment
    HAVE_SCIPY=True
except Exception:
    HAVE_SCIPY=False
rng = np.random.default_rng(0)

def make_data(N,K,T,P,drift,sig=1.0,seed=0):
    r=np.random.default_rng(seed)
    C=r.normal(size=(N,P)); C/=np.linalg.norm(C,axis=1,keepdims=True); C*=sig   # persistent signatures
    true_M=np.array([r.integers(0,K,N) for _ in range(T)])                       # random assignment each round
    G=np.zeros((T,K,P))
    for t in range(T):
        D=C+drift*r.normal(size=(N,P))        # per-round update = signature + drift
        for e in range(K):
            G[t,e]=D[true_M[t]==e].sum(0)
    return C,true_M,G

def solve_c(M,G,N):
    T,K,P=G.shape
    A=np.zeros((T*K,N)); H=np.zeros((T*K,P)); r=0
    for t in range(T):
        for e in range(K):
            A[r,M[t]==e]=1.0; H[r]=G[t,e]; r+=1
    return np.linalg.lstsq(A,H,rcond=None)[0]

def assign_round(G_t,C):            # greedy local search: assign N slots to K groups to match group sums
    K,P=G_t.shape; N=C.shape[0]
    M=np.random.default_rng().integers(0,K,N)
    cur=np.array([C[M==e].sum(0) for e in range(K)])
    for _ in range(4):
        moved=False
        for i in range(N):
            g=M[i]; best=g; besterr=np.sum((cur-G_t)**2)
            for e in range(K):
                if e==g: continue
                tryc=cur.copy(); tryc[g]-=C[i]; tryc[e]+=C[i]
                err=np.sum((tryc-G_t)**2)
                if err<besterr-1e-9: besterr=err; best=e; bc=tryc
            if best!=g: cur=bc; M[i]=best; moved=True
        if not moved: break
    return M

def attack(G,N,K,iters=25,restarts=6):
    T=G.shape[0]; best=None; besterr=np.inf
    for _ in range(restarts):
        M=np.array([np.random.default_rng().integers(0,K,N) for _ in range(T)])
        for _ in range(iters):
            C=solve_c(M,G,N)
            M=np.array([assign_round(G[t],C) for t in range(T)])
        C=solve_c(M,G,N)
        err=sum(np.sum((np.array([C[M[t]==e].sum(0) for e in range(K)])-G[t])**2) for t in range(T))
        if err<besterr: besterr=err; best=(M.copy(),C.copy())
    return best

def match_devices(Cr,Ct):
    Cn=Cr/ (np.linalg.norm(Cr,axis=1,keepdims=True)+1e-9); Tn=Ct/(np.linalg.norm(Ct,axis=1,keepdims=True)+1e-9)
    S=Cn@Tn.T
    if HAVE_SCIPY:
        ri,ci=linear_sum_assignment(-S); perm=np.empty(len(ri),int); perm[ri]=ci; return perm
    perm=np.full(Cr.shape[0],-1); used=set()
    for i in np.argsort(-S.max(1)):
        for j in np.argsort(-S[i]):
            if j not in used: perm[i]=j; used.add(j); break
    return perm

def grouping_acc(Mr,Cr,Mt,Ct,K):
    perm=match_devices(Cr,Ct)                 # recovered slot i -> true device perm[i]
    T,N=Mt.shape; tot=0; cor=0
    for t in range(T):
        # recovered group of true-device d:
        rg=np.empty(N,int)
        for i in range(N): rg[perm[i]]=Mr[t,i]
        best=0
        for pp in permutations(range(K)):
            m=np.array(pp); cor_p=np.sum(m[rg]==Mt[t]); best=max(best,cor_p)
        cor+=best; tot+=N
    return cor/tot

print("Synthetic hidden-membership recovery (N=20, K=4, P=40). random baseline = 0.25")
print(f"{'drift':>6} {'T=30':>8} {'T=60':>8} {'T=120':>8}")
for drift in [0.0,0.05,0.1,0.3,0.6,1.0]:
    row=[]
    for T in [30,60,120]:
        C,Mt,G=make_data(20,4,T,40,drift,seed=7)
        Mr,Cr=attack(G,20,4)
        row.append(grouping_acc(Mr,Cr,Mt,C,4))
    print(f"{drift:>6} "+" ".join(f"{v:>8.2f}" for v in row))
