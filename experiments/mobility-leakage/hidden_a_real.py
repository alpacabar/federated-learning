"""Step 2: hidden-membership (de-anonymization) attack on a REAL uniform CIFAR log.
The cloud sees only the per-round edge SUMS, NOT who was in each group, and tries to
recover the grouping by alternating membership<->signature estimation. Runs on the fc2
slice (class-discriminative, fast). Needs a uniform log (hfl_dp.py with --noise_mult 0)."""
import argparse, numpy as np
from itertools import permutations
from model import SmallCNN
try:
    from scipy.optimize import linear_sum_assignment; HAVE=True
except Exception: HAVE=False

def fc2_start():
    m=SmallCNN(); off=0
    for n,p in m.named_parameters():
        if n=="fc2.weight": return off, off+p.numel()+10, (10,128)
        off+=p.numel()

def solve_c(M,G,N):
    T,K,P=G.shape; A=np.zeros((T*K,N)); H=np.zeros((T*K,P)); r=0
    for t in range(T):
        for e in range(K): A[r,M[t]==e]=1.0; H[r]=G[t,e]; r+=1
    return np.linalg.lstsq(A,H,rcond=None)[0]

def assign_round(Gt,C,rng):
    K,P=Gt.shape; N=C.shape[0]; M=rng.integers(0,K,N); cur=np.array([C[M==e].sum(0) for e in range(K)])
    for _ in range(5):
        moved=False
        for i in range(N):
            g=M[i]; besterr=np.sum((cur-Gt)**2); best=g; bc=None
            for e in range(K):
                if e==g: continue
                tryc=cur.copy(); tryc[g]-=C[i]; tryc[e]+=C[i]; err=np.sum((tryc-Gt)**2)
                if err<besterr-1e-9: besterr=err; best=e; bc=tryc
            if best!=g: cur=bc; M[i]=best; moved=True
        if not moved: break
    return M

def attack(G,N,K,iters=25,restarts=6,seed=0):
    rng=np.random.default_rng(seed); T=G.shape[0]; best=None; be=np.inf
    for _ in range(restarts):
        M=np.array([rng.integers(0,K,N) for _ in range(T)])
        for _ in range(iters):
            C=solve_c(M,G,N); M=np.array([assign_round(G[t],C,rng) for t in range(T)])
        C=solve_c(M,G,N)
        err=sum(np.sum((np.array([C[M[t]==e].sum(0) for e in range(K)])-G[t])**2) for t in range(T))
        if err<be: be=err; best=(M.copy(),C.copy())
    return best

def match(Cr,Ct):
    a=Cr/(np.linalg.norm(Cr,axis=1,keepdims=True)+1e-9); b=Ct/(np.linalg.norm(Ct,axis=1,keepdims=True)+1e-9); S=a@b.T
    if HAVE:
        ri,ci=linear_sum_assignment(-S); perm=np.empty(len(ri),int); perm[ri]=ci; return perm
    perm=np.full(Cr.shape[0],-1); used=set()
    for i in np.argsort(-S.max(1)):
        for j in np.argsort(-S[i]):
            if j not in used: perm[i]=j; used.add(j); break
    return perm

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--log",required=True); ap.add_argument("--alpha",type=float,default=0.3); ap.add_argument("--seed",type=int,default=0)
    a=ap.parse_args()
    d=np.load(a.log); S=d["edge_sum"]; Mt=d["membership"]; tv=d["true_avg"]; N,K,T=d["meta"]; N,K,T=int(N),int(K),int(T)
    w0,w1,wsh=fc2_start(); G=S[:,:,w0:w1]; Cs_true=tv[:,w0:w1]
    Mr,Cr=attack(G,N,K,seed=a.seed)
    perm=match(Cr,Cs_true)
    tot=cor=0
    for t in range(T):
        rg=np.empty(N,int)
        for i in range(N): rg[perm[i]]=Mr[t,i]
        cor+=max(np.sum(np.array(pp)[rg]==Mt[t]) for pp in permutations(range(K))); tot+=N
    gacc=cor/tot
    from torchvision import datasets
    from data import dirichlet_split
    lb=np.array(datasets.CIFAR10("./data",train=True,download=False).targets); dev=dirichlet_split(lb,N,a.alpha,a.seed)
    dom=np.array([np.bincount(lb[dd],minlength=10).argmax() for dd in dev])
    def predclass(vec): return int(np.linalg.norm(vec[:1280].reshape(10,128),axis=1).argmax())
    rec_for_dev=np.empty((N,G.shape[2]))
    for i in range(N): rec_for_dev[perm[i]]=Cr[i]
    prop=np.mean([predclass(rec_for_dev[dd])==dom[dd] for dd in range(N)])
    print(f"hidden-membership recovery accuracy: {gacc:.2f}  (random {1/K:.2f})")
    print(f"dominant-class leakage from DE-ANONYMIZED signatures: {prop:.2f}  (random 0.10)")

if __name__=="__main__": main()
