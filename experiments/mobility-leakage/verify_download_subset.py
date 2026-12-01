import os, urllib.request, concurrent.futures as cf, numpy as np
from io import BytesIO
try:
    from PIL import Image
except Exception as e:
    print("noPIL", e)
BASE="https://raw.githubusercontent.com/YoongiKim/CIFAR-10-images/master"
classes=["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]
PER=150
def fetch(args):
    ci,c,i=args
    u=f"{BASE}/train/{c}/{i:04d}.jpg"
    try:
        b=urllib.request.urlopen(u,timeout=30).read()
        im=Image.open(BytesIO(b)).convert("RGB").resize((32,32))
        return ci,i,np.asarray(im,dtype=np.uint8)
    except Exception:
        return ci,i,None
jobs=[(ci,c,i) for ci,c in enumerate(classes) for i in range(PER)]
X=np.zeros((len(jobs),32,32,3),np.uint8); y=np.zeros(len(jobs),np.int64); ok=0
with cf.ThreadPoolExecutor(max_workers=24) as ex:
    for k,(ci,i,arr) in enumerate(ex.map(fetch,jobs)):
        if arr is not None:
            X[ok]=arr; y[ok]=ci; ok+=1
X=X[:ok]; y=y[:ok]
np.savez_compressed("cifar_subset.npz",X=X,y=y)
print("downloaded",ok,"images, shape",X.shape, "classes",np.bincount(y))
