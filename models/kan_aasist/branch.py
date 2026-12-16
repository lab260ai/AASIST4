import torch, torch.nn as nn

from .hsgal import HtrgGraphAttentionLayer
from .gpool import GraphPool
from .hsgal import HtrgGraphAttentionLayer_MHSA


class HSGALBranch_v1(nn.Module):
    def __init__(self, gat_dims, temperatures, pool_ratios, size=200, layer="KANLinear", attention_type="classic"):
        super().__init__()

        self.master = nn.Parameter(torch.randn(1, 1, gat_dims[0]))
        if attention_type == "classic":
            self.HtrgGAT_layer_ST1 = HtrgGraphAttentionLayer(
                gat_dims[0], gat_dims[1], temperature=temperatures[2], size=size, layer=layer
            )
            self.HtrgGAT_layer_ST2 = HtrgGraphAttentionLayer(
                gat_dims[1], gat_dims[1], temperature=temperatures[2], size=size, layer=layer
            )
        elif attention_type == "mhsa":
            self.HtrgGAT_layer_ST1 = HtrgGraphAttentionLayer_MHSA(
                gat_dims[0], gat_dims[1], temperature=temperatures[2], size=size, layer=layer
            )
            self.HtrgGAT_layer_ST2 = HtrgGraphAttentionLayer_MHSA(
                gat_dims[1], gat_dims[1], temperature=temperatures[2], size=size, layer=layer
            )

        self.pool_hS = GraphPool(pool_ratios[2], gat_dims[1], 0.3, size=size, layer=layer)
        self.pool_hT = GraphPool(pool_ratios[2], gat_dims[1], 0.3, size=size, layer=layer)

        self.drop_way = nn.Dropout(0.2, inplace=True)

    def forward(self, out_t, out_s):
        out_T, out_S,  master = self.HtrgGAT_layer_ST1(
            out_t, out_s, master=self.master
        )

        out_S = self.pool_hS(out_S)
        out_T = self.pool_hT(out_T)

        out_T_aug, out_S_aug, master_aug = self.HtrgGAT_layer_ST2(
            out_T, out_S, master=master
        )
        out_T = out_T + out_T_aug
        out_S = out_S + out_S_aug
        master = master + master_aug

        out_T = self.drop_way(out_T)
        out_S = self.drop_way(out_S)
        master = self.drop_way(master)

        return out_T, out_S, master


class HSGALBranch_v2(nn.Module):
    def __init__(self, gat_dims, temperatures, pool_ratios, size=200, layer="KANLinear"):
        super().__init__()

        self.master = nn.Parameter(torch.randn(1, 1, gat_dims[0]))
        self.HtrgGAT_layer_ST1 = HtrgGraphAttentionLayer(
            gat_dims[0], gat_dims[1], temperature=temperatures[2], size=size, layer=layer
        )
        self.HtrgGAT_layer_ST2 = HtrgGraphAttentionLayer(
            gat_dims[1], gat_dims[1], temperature=temperatures[2], size=size, layer=layer
        )
        self.HtrgGAT_layer_ST3 = HtrgGraphAttentionLayer(
            gat_dims[1], gat_dims[1], temperature=temperatures[2], size=size, layer=layer
        )

        self.pool_hS = GraphPool(pool_ratios[2], gat_dims[1], 0.3, size=size, layer=layer)
        self.pool_hT = GraphPool(pool_ratios[2], gat_dims[1], 0.3, size=size, layer=layer)

        self.drop_way = nn.Dropout(0.2, inplace=True)

    def forward(self, out_t, out_s):
        out_T, out_S,  master = self.HtrgGAT_layer_ST1(
            out_t, out_s, master=self.master
        )

        out_S = self.pool_hS(out_S)
        out_T = self.pool_hT(out_T)

        out_T_aug, out_S_aug, master_aug = self.HtrgGAT_layer_ST2(
            out_T, out_S, master=master
        )

        out_T_after, out_S_after, master_after = self.HtrgGAT_layer_ST3(
            out_T_aug, out_S_aug, master=master_aug
        )
        out_T = out_T + out_T_aug + out_T_after
        out_S = out_S + out_S_aug + out_S_after
        master = master + master_aug + master_after

        out_T = self.drop_way(out_T)
        out_S = self.drop_way(out_S)
        master = self.drop_way(master)

        return out_T, out_S, master


class HSGALBranch_v3(nn.Module):
    def __init__(self, gat_dims, temperatures, pool_ratios, size=200, layer="KANLinear"):
        super().__init__()

        self.master = nn.Parameter(torch.randn(1, 1, gat_dims[0]))
        self.HtrgGAT_layer_ST0 = HtrgGraphAttentionLayer(
            gat_dims[0], gat_dims[0], temperature=temperatures[2], size=size, layer=layer
        )
        self.HtrgGAT_layer_ST1 = HtrgGraphAttentionLayer(
            gat_dims[0], gat_dims[1], temperature=temperatures[2], size=size, layer=layer
        )
        self.HtrgGAT_layer_ST2 = HtrgGraphAttentionLayer(
            gat_dims[1], gat_dims[1], temperature=temperatures[2], size=size, layer=layer
        )
        self.HtrgGAT_layer_ST3 = HtrgGraphAttentionLayer(
            gat_dims[1], gat_dims[1], temperature=temperatures[2], size=size, layer=layer
        )

        self.pool_hS = GraphPool(pool_ratios[2], gat_dims[1], 0.3, size=size, layer=layer)
        self.pool_hT = GraphPool(pool_ratios[2], gat_dims[1], 0.3, size=size, layer=layer)

        self.drop_way = nn.Dropout(0.2, inplace=True)

    def forward(self, out_t, out_s):
        out_T_before, out_S_before, master_before = self.HtrgGAT_layer_ST0(
            out_t, out_s, master=self.master
        )
        out_T, out_S,  master = self.HtrgGAT_layer_ST1(
            out_T_before, out_S_before, master=master_before
        )

        out_S = self.pool_hS(out_S)
        out_T = self.pool_hT(out_T)

        out_T_aug, out_S_aug, master_aug = self.HtrgGAT_layer_ST2(
            out_T, out_S, master=master
        )

        out_T_after, out_S_after, master_after = self.HtrgGAT_layer_ST3(
            out_T_aug, out_S_aug, master=master_aug
        )
        out_T = out_T + out_T_aug + out_T_after
        out_S = out_S + out_S_aug + out_S_after
        master = master + master_aug + master_after

        out_T = self.drop_way(out_T)
        out_S = self.drop_way(out_S)
        master = self.drop_way(master)

        return out_T, out_S, master
