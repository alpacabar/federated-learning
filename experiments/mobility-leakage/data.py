import numpy as np, torch
from torchvision import datasets, transforms

def load_cifar10(root="./data"):
    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Normalize((0.4914,0.4822,0.4465),(0.247,0.243,0.261))])
    tr = datasets.CIFAR10(root, train=True,  download=True, transform=tf)
    te = datasets.CIFAR10(root, train=False, download=True, transform=tf)
    return tr, te

def dirichlet_split(labels, n_devices, alpha, seed=0):
    """Non-IID label split: returns list of index arrays, one per device."""
    rng = np.random.default_rng(seed); labels = np.array(labels); C = labels.max()+1
    dev = [[] for _ in range(n_devices)]
    for c in range(C):
        idx = rng.permutation(np.where(labels==c)[0])
        prop = rng.dirichlet([alpha]*n_devices)
        cuts = (np.cumsum(prop)*len(idx)).astype(int)[:-1]
        for i, part in enumerate(np.split(idx, cuts)):
            dev[i] += part.tolist()
    return [np.array(sorted(v)) for v in dev]
