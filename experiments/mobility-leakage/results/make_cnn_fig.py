import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, numpy as np
p=[0.0,0.05,0.1,0.3]; cos_med=[0.365,0.590,0.717,0.852]; cos_min=[0.034,0.208,0.107,0.277]; rank=[4,20,20,20]
x=np.arange(len(p))
fig,(a1,a2)=plt.subplots(1,2,figsize=(11,4.2))
a1.plot(x,cos_med,"o-",color="#B4400B",label="median over devices")
a1.plot(x,cos_min,"s--",color="#5F5E5A",label="worst device (min)")
a1.set_xticks(x); a1.set_xticklabels([f"p={v}" for v in p]); a1.set_ylim(-0.05,1.0)
a1.set_ylabel("cosine(recovered, true time-avg update)"); a1.set_xlabel("client move probability per round")
a1.set_title("CIFAR-10 non-IID, SmallCNN, T=80: update recovery"); a1.grid(alpha=.3); a1.legend(fontsize=8)
a1.annotate("static tree:\nnot solvable",(0,0.365),xytext=(0.15,0.52),fontsize=8,color="#0F6E56",
            arrowprops=dict(arrowstyle="->",color="#0F6E56"))
bars=a2.bar(x,rank,color=["#0F6E56" if r<20 else "#B4400B" for r in rank]); a2.axhline(20,ls="--",c="gray",lw=1)
a2.set_xticks(x); a2.set_xticklabels([f"p={v}" for v in p]); a2.set_ylabel("rank of membership matrix A (of 20)")
a2.set_title("Mobility makes the system solvable"); a2.set_ylim(0,22)
for b,r in zip(bars,rank): a2.text(b.get_x()+b.get_width()/2,r+0.4,str(r),ha="center",fontsize=9)
plt.tight_layout(); plt.savefig("cnn_attack_summary.png",dpi=130); print("saved cnn_attack_summary.png")
