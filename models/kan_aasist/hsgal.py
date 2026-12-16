import torch, torch.nn as nn, torch.nn.functional as F
from .kanlinear import KANLinear
from .linear_plus import LinearPlus


class HtrgGraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim, size, layer="KANLinear", **kwargs):
        super().__init__()
        if layer == "Linear":
            self.proj_type1 = nn.Linear(in_dim, in_dim)
            self.proj_type2 = nn.Linear(in_dim, in_dim)
            self.att_proj = nn.Linear(in_dim, out_dim)
            self.att_projM = nn.Linear(in_dim, out_dim)
            self.proj_with_att = nn.Linear(in_dim, out_dim)
            self.proj_without_att = nn.Linear(in_dim, out_dim)
            self.proj_with_attM = nn.Linear(in_dim, out_dim)
            self.proj_without_attM = nn.Linear(in_dim, out_dim)
        elif "LinearPlus" in layer:
            self.proj_type1 = LinearPlus(in_dim, in_dim, factor=float(layer.replace("LinearPlus", "")))
            self.proj_type2 = LinearPlus(in_dim, in_dim, factor=float(layer.replace("LinearPlus", "")))
            self.att_proj = LinearPlus(in_dim, out_dim, factor=float(layer.replace("LinearPlus", "")))
            self.att_projM = LinearPlus(in_dim, out_dim, factor=float(layer.replace("LinearPlus", "")))
            self.proj_with_att = LinearPlus(in_dim, out_dim, factor=float(layer.replace("LinearPlus", "")))
            self.proj_without_att = LinearPlus(in_dim, out_dim, factor=float(layer.replace("LinearPlus", "")))
            self.proj_with_attM = LinearPlus(in_dim, out_dim, factor=float(layer.replace("LinearPlus", "")))
            self.proj_without_attM = LinearPlus(in_dim, out_dim, factor=float(layer.replace("LinearPlus", "")))
        else:
            self.proj_type1 = KANLinear(in_dim, in_dim)
            self.proj_type2 = KANLinear(in_dim, in_dim)
            self.att_proj = KANLinear(in_dim, out_dim)
            self.att_projM = KANLinear(in_dim, out_dim)
            self.proj_with_att = KANLinear(in_dim, out_dim)
            self.proj_without_att = KANLinear(in_dim, out_dim)
            self.proj_with_attM = KANLinear(in_dim, out_dim)
            self.proj_without_attM = KANLinear(in_dim, out_dim)
        self.att_weight11 = self._init_new_params(out_dim, 1)
        self.att_weight22 = self._init_new_params(out_dim, 1)
        self.att_weight12 = self._init_new_params(out_dim, 1)
        self.att_weightM = self._init_new_params(out_dim, 1)
        self.bn = nn.BatchNorm1d(out_dim)
        self.input_drop = nn.Dropout(p=0.2)
        self.act = nn.SELU(inplace=True)
        self.temp = 1.
        if "temperature" in kwargs:
            self.temp = kwargs["temperature"]

    def forward(self, x1, x2, master=None):
        '''
        x1  :(#bs, #node, #dim)
        x2  :(#bs, #node, #dim)
        '''
        num_type1 = x1.size(1)
        num_type2 = x2.size(1)

        x1 = self.proj_type1(x1)
        x2 = self.proj_type2(x2)

        x = torch.cat([x1, x2], dim=1)

        if master is None:
            master = torch.mean(x, dim=1, keepdim=True)

        # apply input dropout
        x = self.input_drop(x)

        # derive attention map
        att_map = self._derive_att_map(x, num_type1, num_type2)

        # directional edge for master node
        master = self._update_master(x, master)

        # projection
        x = self._project(x, att_map)

        # apply batch norm
        x = self._apply_BN(x)
        # x = self.act(x)

        x1 = x.narrow(1, 0, num_type1)
        x2 = x.narrow(1, num_type1, num_type2)

        return x1, x2, master

    def _update_master(self, x, master):

        att_map = self._derive_att_map_master(x, master)
        master = self._project_master(x, master, att_map)

        return master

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

    def _derive_att_map_master(self, x, master):
        '''
        x           :(#bs, #node, #dim)
        out_shape   :(#bs, #node, #node, 1)
        '''
        att_map = x * master
        att_map = torch.tanh(self.att_projM(att_map))

        att_map = torch.matmul(att_map, self.att_weightM)

        # apply temperature
        att_map = att_map / self.temp

        att_map = F.softmax(att_map, dim=-2)

        return att_map

    def _derive_att_map(self, x, num_type1, num_type2):
        '''
        x           :(#bs, #node, #dim)
        out_shape   :(#bs, #node, #node, 1)
        '''
        att_map = self._pairwise_mul_nodes(x)
        # size: (#bs, #node, #node, #dim_out)
        att_map = torch.tanh(self.att_proj(att_map))
        # size: (#bs, #node, #node, 1)

        att_board = torch.zeros_like(att_map[:, :, :, 0]).unsqueeze(-1)

        att_board[:, :num_type1, :num_type1, :] = torch.matmul(
            att_map[:, :num_type1, :num_type1, :], self.att_weight11)
        att_board[:, num_type1:, num_type1:, :] = torch.matmul(
            att_map[:, num_type1:, num_type1:, :], self.att_weight22)
        att_board[:, :num_type1, num_type1:, :] = torch.matmul(
            att_map[:, :num_type1, num_type1:, :], self.att_weight12)
        att_board[:, num_type1:, :num_type1, :] = torch.matmul(
            att_map[:, num_type1:, :num_type1, :], self.att_weight12)

        att_map = att_board

        # att_map = torch.matmul(att_map, self.att_weight12)

        # apply temperature
        att_map = att_map / self.temp

        att_map = F.softmax(att_map, dim=-2)

        return att_map

    def _project(self, x, att_map):
        x1 = self.proj_with_att(torch.matmul(att_map.squeeze(-1), x))
        x2 = self.proj_without_att(x)

        return x1 + x2

    def _project_master(self, x, master, att_map):

        x1 = self.proj_with_attM(torch.matmul(
            att_map.squeeze(-1).unsqueeze(1), x))
        x2 = self.proj_without_attM(master)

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


# class HtrgGraphAttentionLayer_MultiHead(nn.Module):
#     """Multi-Head Heterogeneous Graph Attention Layer"""
#     def __init__(self, in_dim, out_dim, size, layer="KANLinear", **kwargs):
#         super().__init__()
#         self.num_heads = kwargs.get("num_heads", 4)
#         self.head_dim = out_dim // self.num_heads
#         assert out_dim % self.num_heads == 0, "out_dim must be divisible by num_heads"
        
#         if layer == "Linear":
#             self.proj_type1 = nn.Linear(in_dim, in_dim)
#             self.proj_type2 = nn.Linear(in_dim, in_dim)
#             self.att_proj = nn.Linear(in_dim, out_dim)
#             self.att_projM = nn.Linear(in_dim, out_dim)
#             self.proj_with_att = nn.Linear(in_dim, out_dim)
#             self.proj_without_att = nn.Linear(in_dim, out_dim)
#             self.proj_with_attM = nn.Linear(in_dim, out_dim)
#             self.proj_without_attM = nn.Linear(in_dim, out_dim)
#         elif "LinearPlus" in layer:
#             factor = float(layer.replace("LinearPlus", ""))
#             self.proj_type1 = LinearPlus(in_dim, in_dim, factor=factor)
#             self.proj_type2 = LinearPlus(in_dim, in_dim, factor=factor)
#             self.att_proj = LinearPlus(in_dim, out_dim, factor=factor)
#             self.att_projM = LinearPlus(in_dim, out_dim, factor=factor)
#             self.proj_with_att = LinearPlus(in_dim, out_dim, factor=factor)
#             self.proj_without_att = LinearPlus(in_dim, out_dim, factor=factor)
#             self.proj_with_attM = LinearPlus(in_dim, out_dim, factor=factor)
#             self.proj_without_attM = LinearPlus(in_dim, out_dim, factor=factor)
#         else:
#             self.proj_type1 = KANLinear(in_dim, in_dim)
#             self.proj_type2 = KANLinear(in_dim, in_dim)
#             self.att_proj = KANLinear(in_dim, out_dim)
#             self.att_projM = KANLinear(in_dim, out_dim)
#             self.proj_with_att = KANLinear(in_dim, out_dim)
#             self.proj_without_att = KANLinear(in_dim, out_dim)
#             self.proj_with_attM = KANLinear(in_dim, out_dim)
#             self.proj_without_attM = KANLinear(in_dim, out_dim)
        
#         # Separate attention weights per head for heterogeneous edges
#         self.att_weight11 = self._init_new_params(self.num_heads, self.head_dim, 1)
#         self.att_weight22 = self._init_new_params(self.num_heads, self.head_dim, 1)
#         self.att_weight12 = self._init_new_params(self.num_heads, self.head_dim, 1)
#         self.att_weightM = self._init_new_params(self.num_heads, self.head_dim, 1)
        
#         # Output projection to combine heads
#         self.out_proj = nn.Linear(out_dim, out_dim)
#         self.out_projM = nn.Linear(out_dim, out_dim)
        
#         self.bn = nn.BatchNorm1d(out_dim)
#         self.input_drop = nn.Dropout(p=kwargs.get("dropout", 0.2))
#         self.att_drop = nn.Dropout(p=kwargs.get("att_dropout", 0.1))
#         self.act = nn.SELU(inplace=True)
#         self.temp = kwargs.get("temperature", 1.0)

#     def forward(self, x1, x2, master=None):
#         '''
#         x1  :(#bs, #node, #dim)
#         x2  :(#bs, #node, #dim)
#         '''
#         num_type1 = x1.size(1)
#         num_type2 = x2.size(1)

#         x1 = self.proj_type1(x1)
#         x2 = self.proj_type2(x2)

#         x = torch.cat([x1, x2], dim=1)

#         if master is None:
#             master = torch.mean(x, dim=1, keepdim=True)

#         x = self.input_drop(x)

#         # Multi-head attention map
#         att_map = self._derive_att_map(x, num_type1, num_type2)

#         # Update master with multi-head attention
#         master = self._update_master(x, master)

#         # Projection
#         x = self._project(x, att_map)

#         # Apply batch norm
#         x = self._apply_BN(x)

#         x1 = x.narrow(1, 0, num_type1)
#         x2 = x.narrow(1, num_type1, num_type2)

#         return x1, x2, master

#     def _update_master(self, x, master):
#         att_map = self._derive_att_map_master(x, master)
#         master = self._project_master(x, master, att_map)
#         return master

#     def _pairwise_mul_nodes(self, x):
#         '''
#         x           :(#bs, #node, #dim)
#         out_shape   :(#bs, #node, #node, #dim)
#         '''
#         nb_nodes = x.size(1)
#         x = x.unsqueeze(2).expand(-1, -1, nb_nodes, -1)
#         x_mirror = x.transpose(1, 2)
#         return x * x_mirror

#     def _derive_att_map_master(self, x, master):
#         '''
#         Multi-head attention for master node
#         x           :(#bs, #node, #dim)
#         master      :(#bs, 1, #dim)
#         out_shape   :(#bs, #num_heads, #node, 1)
#         '''
#         bs, num_nodes, _ = x.size()
        
#         att_map = x * master  # (#bs, #node, #dim)
#         att_map = torch.tanh(self.att_projM(att_map))  # (#bs, #node, #out_dim)
        
#         # Reshape for multi-head: (#bs, #node, #num_heads, #head_dim)
#         att_map = att_map.view(bs, num_nodes, self.num_heads, self.head_dim)
#         # (#bs, #num_heads, #node, #head_dim)
#         att_map = att_map.permute(0, 2, 1, 3)
        
#         # Apply attention weights per head: (#bs, #num_heads, #node, 1)
#         att_map = torch.matmul(att_map, self.att_weightM)
        
#         # Temperature scaling
#         att_map = att_map / self.temp
        
#         # Softmax over nodes
#         att_map = F.softmax(att_map, dim=-2)
#         att_map = self.att_drop(att_map)
        
#         return att_map

#     def _derive_att_map(self, x, num_type1, num_type2):
#         '''
#         Multi-head heterogeneous graph attention
#         x           :(#bs, #node, #dim)
#         out_shape   :(#bs, #num_heads, #node, #node, 1)
#         '''
#         bs = x.size(0)
#         num_nodes = x.size(1)
        
#         att_map = self._pairwise_mul_nodes(x)  # (#bs, #node, #node, #dim)
#         att_map = torch.tanh(self.att_proj(att_map))  # (#bs, #node, #node, #out_dim)
        
#         # Reshape for multi-head: (#bs, #node, #node, #num_heads, #head_dim)
#         att_map = att_map.view(bs, num_nodes, num_nodes, self.num_heads, self.head_dim)
#         # (#bs, #num_heads, #node, #node, #head_dim)
#         att_map = att_map.permute(0, 3, 1, 2, 4)
        
#         # Create attention board with heterogeneous edge weights per head
#         att_board = torch.zeros(bs, self.num_heads, num_nodes, num_nodes, 1, 
#                                device=x.device, dtype=x.dtype)
        
#         # type1 -> type1 edges
#         att_board[:, :, :num_type1, :num_type1, :] = torch.matmul(
#             att_map[:, :, :num_type1, :num_type1, :], self.att_weight11)
#         # type2 -> type2 edges
#         att_board[:, :, num_type1:, num_type1:, :] = torch.matmul(
#             att_map[:, :, num_type1:, num_type1:, :], self.att_weight22)
#         # type1 -> type2 edges
#         att_board[:, :, :num_type1, num_type1:, :] = torch.matmul(
#             att_map[:, :, :num_type1, num_type1:, :], self.att_weight12)
#         # type2 -> type1 edges
#         att_board[:, :, num_type1:, :num_type1, :] = torch.matmul(
#             att_map[:, :, num_type1:, :num_type1, :], self.att_weight12)
        
#         # Temperature scaling
#         att_board = att_board / self.temp
        
#         # Softmax over source nodes (dim=-2)
#         att_board = F.softmax(att_board, dim=-2)
#         att_board = self.att_drop(att_board)
        
#         return att_board

#     def _project(self, x, att_map):
#         '''
#         x       :(#bs, #node, #dim)
#         att_map :(#bs, #num_heads, #node, #node, 1)
#         '''
#         bs, num_nodes, in_dim = x.size()
        
#         # Project x and reshape for multi-head
#         x_proj = self.proj_with_att(x)  # (#bs, #node, #out_dim)
#         x_proj = x_proj.view(bs, num_nodes, self.num_heads, self.head_dim)
#         x_proj = x_proj.permute(0, 2, 1, 3)  # (#bs, #num_heads, #node, #head_dim)
        
#         # Apply attention: aggregate neighbors
#         # att_map: (#bs, #num_heads, #node, #node, 1) -> squeeze -> (#bs, #num_heads, #node, #node)
#         att_map_squeezed = att_map.squeeze(-1)
#         # matmul: (#bs, #num_heads, #node, #node) x (#bs, #num_heads, #node, #head_dim)
#         x1 = torch.matmul(att_map_squeezed, x_proj)  # (#bs, #num_heads, #node, #head_dim)
        
#         # Reshape back: (#bs, #node, #out_dim)
#         x1 = x1.permute(0, 2, 1, 3).contiguous()
#         x1 = x1.view(bs, num_nodes, -1)
        
#         # Output projection
#         x1 = self.out_proj(x1)
        
#         # Skip connection
#         x2 = self.proj_without_att(x)
        
#         return x1 + x2

#     def _project_master(self, x, master, att_map):
#         '''
#         x       :(#bs, #node, #dim)
#         master  :(#bs, 1, #dim)
#         att_map :(#bs, #num_heads, #node, 1)
#         '''
#         bs, num_nodes, in_dim = x.size()
        
#         # Project x and reshape for multi-head
#         x_proj = self.proj_with_attM(x)  # (#bs, #node, #out_dim)
#         x_proj = x_proj.view(bs, num_nodes, self.num_heads, self.head_dim)
#         x_proj = x_proj.permute(0, 2, 1, 3)  # (#bs, #num_heads, #node, #head_dim)
        
#         # att_map: (#bs, #num_heads, #node, 1) -> (#bs, #num_heads, 1, #node)
#         att_map_t = att_map.squeeze(-1).unsqueeze(2)
#         # matmul: (#bs, #num_heads, 1, #node) x (#bs, #num_heads, #node, #head_dim)
#         x1 = torch.matmul(att_map_t, x_proj)  # (#bs, #num_heads, 1, #head_dim)
        
#         # Reshape back: (#bs, 1, #out_dim)
#         x1 = x1.permute(0, 2, 1, 3).contiguous()
#         x1 = x1.view(bs, 1, -1)
        
#         # Output projection
#         x1 = self.out_projM(x1)
        
#         # Skip connection
#         x2 = self.proj_without_attM(master)
        
#         return x1 + x2

#     def _apply_BN(self, x):
#         org_size = x.size()
#         x = x.view(-1, org_size[-1])
#         x = self.bn(x)
#         x = x.view(org_size)
#         return x

#     def _init_new_params(self, *size):
#         out = nn.Parameter(torch.FloatTensor(*size))
#         nn.init.xavier_normal_(out)
#         return out


class HtrgGraphAttentionLayer_MHSA(nn.Module):
    def __init__(self, in_dim, out_dim, size, layer="KANLinear", **kwargs):
        super().__init__()
        # Type projections
        self.proj_type1 = nn.Linear(in_dim, in_dim)
        self.proj_type2 = nn.Linear(in_dim, in_dim)

        # Multi-Head Self-Attention for nodes
        num_heads = kwargs.get("num_heads", 8)
        dropout = kwargs.get("dropout", 0.2)
        self.mhsa = nn.MultiheadAttention(
            embed_dim=in_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        # Cross-attention for master node (master attends to all nodes)
        self.mhsa_master = nn.MultiheadAttention(
            embed_dim=in_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        # Projection layers for nodes (with skip connection)
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)

        # Projection layers for master (with skip connection)
        self.proj_with_attM = nn.Linear(in_dim, out_dim)
        self.proj_without_attM = nn.Linear(in_dim, out_dim)

        # Batch norm
        self.bn = nn.BatchNorm1d(out_dim)

        # Dropout for inputs
        self.input_drop = nn.Dropout(p=0.2)

        # Activation
        self.act = nn.SELU(inplace=True)

    def forward(self, x1, x2, master=None):
        '''
        x1  :(#bs, #node1, #dim)
        x2  :(#bs, #node2, #dim)
        '''
        num_type1 = x1.size(1)
        num_type2 = x2.size(1)

        x1 = self.proj_type1(x1)
        x2 = self.proj_type2(x2)

        x = torch.cat([x1, x2], dim=1)

        if master is None:
            master = torch.mean(x, dim=1, keepdim=True)

        # apply input dropout
        x = self.input_drop(x)

        # apply multi-head self-attention on nodes
        att_output = self._derive_att_map(x)

        # update master node via cross-attention
        master = self._update_master(x, master)

        # projection with skip connection
        x = self._project(x, att_output)

        # apply batch norm
        x = self._apply_BN(x)
        # x = self.act(x)

        x1 = x.narrow(1, 0, num_type1)
        x2 = x.narrow(1, num_type1, num_type2)

        return x1, x2, master

    def _update_master(self, x, master):
        '''
        Update master node via cross-attention (master attends to all nodes)
        x       :(#bs, #node, #dim)
        master  :(#bs, 1, #dim)
        '''
        att_output = self._derive_att_map_master(x, master)
        master = self._project_master(master, att_output)
        return master

    def _derive_att_map_master(self, x, master):
        '''
        Cross-attention: master (query) attends to nodes (key, value)
        x       :(#bs, #node, #dim)
        master  :(#bs, 1, #dim) or (1, 1, #dim) if from Parameter
        out     :(#bs, 1, #dim)
        '''
        # Expand master to match batch size of x if needed
        if master.size(0) != x.size(0):
            master = master.expand(x.size(0), -1, -1)
        # master as query, x as key and value
        att_output, _ = self.mhsa_master(master, x, x)
        return att_output

    def _derive_att_map(self, x):
        '''
        Apply Multi-Head Self-Attention on concatenated nodes
        x       :(#bs, #node, #dim)
        out     :(#bs, #node, #dim)
        '''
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

    def _project_master(self, master, att_output):
        '''
        Project master attention output with skip connection
        master      :(#bs, 1, #dim) - original master
        att_output  :(#bs, 1, #dim) - cross-attention output
        '''
        x1 = self.proj_with_attM(att_output)
        x2 = self.proj_without_attM(master)
        return x1 + x2

    def _apply_BN(self, x):
        org_size = x.size()
        x = x.view(-1, org_size[-1])
        x = self.bn(x)
        x = x.view(org_size)
        return x
