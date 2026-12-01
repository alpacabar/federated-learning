import torch, torch.nn as nn, torch.nn.functional as F

class SmallCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.c1 = nn.Conv2d(3, 16, 3, padding=1)
        self.c2 = nn.Conv2d(16, 32, 3, padding=1)
        self.fc1 = nn.Linear(32*8*8, 128)
        self.fc2 = nn.Linear(128, num_classes)
    def forward(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        x = x.flatten(1)
        return self.fc2(F.relu(self.fc1(x)))

def flat_params(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])

def set_flat_params(model, vec):
    i = 0
    for p in model.parameters():
        n = p.numel(); p.data.copy_(vec[i:i+n].view_as(p)); i += n
