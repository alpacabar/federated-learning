import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, numpy as np
labels=["p=0.0","p=0.05","p=0.1","p=0.3"]; rec=[0.20,0.20,0.40,0.50]; ora=[0.55,0.60,0.50,0.50]
x=np.arange(len(labels)); w=0.36
plt.figure(figsize=(7.2,4.3))
plt.bar(x-w/2,ora,w,label="from true update (oracle)",color="#5F5E5A")
plt.bar(x+w/2,rec,w,label="from recovered update (attack)",color="#B4400B")
plt.axhline(0.10,ls="--",c="gray",lw=1,label="random (1/10)")
plt.xticks(x,labels); plt.ylim(0,0.75); plt.ylabel("dominant-class inference accuracy")
plt.xlabel("client move probability per round")
plt.title("Property inference from recovered updates (CIFAR-10 non-IID)")
plt.legend(fontsize=8); plt.grid(axis="y",alpha=.3); plt.tight_layout()
plt.savefig("property_inference.png",dpi=130); print("saved")
