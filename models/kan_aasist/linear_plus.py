import torch.nn as nn


class LinearPlus(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, factor=1, activation=nn.ReLU):
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim

        act_fn = activation()

        self.mlp1 = nn.Linear(input_dim, int(output_dim * factor))
        # print(output_dim * factor)
        self.act1 = act_fn
        self.dp = nn.Dropout(0.1)
        self.mlp2 = nn.Linear(int(output_dim * factor), output_dim)
        self.dp2 = nn.Dropout(0.1)

    def forward(self, x):
        x = self.mlp1(x)
        x = self.act1(x)
        x = self.dp(x)
        x = self.mlp2(x)
        x = self.dp2(x)
        return x
