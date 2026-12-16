import torch, torch.nn as nn, torch.nn.functional as F
from .kanlinear import KANLinear
from .linear_plus import LinearPlus


class GraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim, layer="KANLinear", **kwargs):
        super().__init__()
        # attention map
        if layer == "Linear":
            self.att_proj = nn.Linear(in_dim, out_dim)
            self.proj_with_att = nn.Linear(in_dim, out_dim)
            self.proj_without_att = nn.Linear(in_dim, out_dim)
        elif "LinearPlus" in layer:
            self.att_proj = LinearPlus(in_dim, out_dim, factor=float(layer.replace("LinearPlus", "")))
            self.proj_with_att = LinearPlus(in_dim, out_dim, factor=float(layer.replace("LinearPlus", "")))
            self.proj_without_att = LinearPlus(in_dim, out_dim, factor=float(layer.replace("LinearPlus", "")))
        else:
            self.att_proj = KANLinear(in_dim, out_dim)
            self.proj_with_att = KANLinear(in_dim, out_dim)
            self.proj_without_att = KANLinear(in_dim, out_dim)
        self.att_weight = self._init_new_params(out_dim, 1)

        # batch norm
        self.bn = nn.BatchNorm1d(out_dim)

        # dropout for inputs
        self.input_drop = nn.Dropout(p=0.2)

        # activate
        self.act = nn.SELU(inplace=True)

        # temperature
        self.temp = 1.
        if "temperature" in kwargs:
            self.temp = kwargs["temperature"]

    def forward(self, x):
        '''
        x   :(#bs, #node, #dim)
        '''
        # apply input dropout
        x = self.input_drop(x)

        # derive attention map
        att_map = self._derive_att_map(x)

        # projection
        x = self._project(x, att_map)

        # apply batch norm
        x = self._apply_BN(x)
        x = self.act(x)
        return x

    def _pairwise_mul_nodes(self, x):
        '''
        Calculates pairwise multiplication of nodes.
        - for attention map
        x           :(#bs, #node, #dim)
        out_shape   :(#bs, #node, #node, #dim)
        '''

        nb_nodes = x.size(1)
        x = x.unsqueeze(2).expand(-1, -1, nb_nodes, -1)
        x_mirror = x.transpose(1, 2)

        return x * x_mirror

    def _derive_att_map(self, x):
        '''
        x           :(#bs, #node, #dim)
        out_shape   :(#bs, #node, #node, 1)
        '''
        att_map = self._pairwise_mul_nodes(x)
        # size: (#bs, #node, #node, #dim_out)
        att_map = torch.tanh(self.att_proj(att_map))
        # size: (#bs, #node, #node, 1)
        att_map = torch.matmul(att_map, self.att_weight)

        # apply temperature
        att_map = att_map / self.temp

        att_map = F.softmax(att_map, dim=-2)

        return att_map

    def _project(self, x, att_map):
        x1 = self.proj_with_att(torch.matmul(att_map.squeeze(-1), x))
        x2 = self.proj_without_att(x)

        return x1 + x2

    def _apply_BN(self, x):
        org_size = x.size()
        x = x.view(-1, org_size[-1])
        x = self.bn(x)
        x = x.view(org_size)

        return x

    def _init_new_params(self, *size):
        out = nn.Parameter(torch.FloatTensor(*size))
        nn.init.xavier_normal_(out)
        return out


class GraphMHSALayer(nn.Module):
    def __init__(self, in_dim, out_dim, layer="Linear", **kwargs):
        super().__init__()
        # Multi-Head Self-Attention
        num_heads = kwargs.get("num_heads", 8)
        dropout = kwargs.get("dropout", 0.2)
        self.mhsa = nn.MultiheadAttention(
            embed_dim=in_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        # Projection layers
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)

        # batch norm
        self.bn = nn.BatchNorm1d(out_dim)

        # dropout for inputs
        self.input_drop = nn.Dropout(p=0.2)

        # activate
        self.act = nn.SELU(inplace=True)

    def forward(self, x):
        '''
        x   :(#bs, #node, #dim)
        '''
        # apply input dropout
        x = self.input_drop(x)

        # apply multi-head self-attention
        att_output = self._derive_att_map(x)

        # projection with skip connection
        x = self._project(x, att_output)

        # apply batch norm
        x = self._apply_BN(x)
        x = self.act(x)
        return x

    def _derive_att_map(self, x):
        '''
        Apply Multi-Head Self-Attention
        x           :(#bs, #node, #dim)
        out_shape   :(#bs, #node, #dim)
        '''
        # MHSA expects (batch, seq_len, embed_dim) with batch_first=True
        att_output, _ = self.mhsa(x, x, x)
        return att_output

    def _project(self, x, att_output):
        '''
        Project attention output and input with skip connection
        x           :(#bs, #node, #dim) - original input
        att_output  :(#bs, #node, #dim) - MHSA output
        '''
        x1 = self.proj_with_att(att_output)
        x2 = self.proj_without_att(x)

        return x1 + x2

    def _apply_BN(self, x):
        org_size = x.size()
        x = x.view(-1, org_size[-1])
        x = self.bn(x)
        x = x.view(org_size)

        return x

    def _init_new_params(self, *size):
        out = nn.Parameter(torch.FloatTensor(*size))
        nn.init.xavier_normal_(out)
        return out