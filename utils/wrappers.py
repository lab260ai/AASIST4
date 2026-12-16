import torch
from torch import nn


class CrossEntropyWrapper(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.loss = nn.CrossEntropyLoss(weight=torch.FloatTensor(weight))

    def forward(self, x1, x2):
        return self.loss(x1, x2)
