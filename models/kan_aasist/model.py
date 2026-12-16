"""KAN-AASIST model implementation for AASIST3.1."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger

from .kanlinear import KANLinear
from .linear_plus import LinearPlus
from .gat import GraphAttentionLayer, GraphMHSALayer
from .gpool import GraphPool
from .encoder import Encoder, Res2NetEncoder, ConvNeXtEncoder
from .branch import HSGALBranch_v2, HSGALBranch_v1, HSGALBranch_v3
from ..registry import ModelRegistry


@ModelRegistry.register_aasist("mlp")
class MLP(nn.Module):
    """Default MLP classifier"""

    def __init__(
        self,
        input_dim,
        n_layers=2,
        hidden_dim=128,
        dropout=0.1,
        activation_fn=nn.ReLU,
        **kwargs
    ):
        super().__init__()
        layers = []
        in_dim = input_dim
        for i in range(n_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(activation_fn())
            layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, 2))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)


@ModelRegistry.register_aasist("kanaasist")
class KANAASIST(nn.Module):
    """KAN-AASIST model with graph attention layers."""

    def __init__(
        self,
        d_args={
            "architecture": "AASIST",
            "nb_samp": 64600,
            "filts": [512, [1, 32], [32, 32], [32, 64], [64, 64]],
            "gat_dims": [64, 32],
            "pool_ratios": [0.5, 0.5, 0.5, 0.5],
            "temperatures": [2.0, 2.0, 100.0, 100.0]
        },
        encoder=ConvNeXtEncoder,
        size=200,
        n_frames=400,
        layer_type="KANLinear",
        **kwargs
    ):
        super().__init__()

        layer = layer_type
        self.d_args = d_args
        filts = d_args["filts"]
        gat_dims = d_args["gat_dims"]
        pool_ratios = d_args["pool_ratios"]
        temperatures = d_args["temperatures"]
        enc_channels = filts[-1][-1]

        self.drop = nn.Dropout(0.5, inplace=True)
        self.drop_way = nn.Dropout(0.2, inplace=True)

        self.attention = nn.Sequential(
            nn.Conv2d(enc_channels, enc_channels * 2, kernel_size=(1, 1)),
            nn.SELU(inplace=True),
            nn.BatchNorm2d(enc_channels * 2),
            nn.Conv2d(enc_channels * 2, enc_channels, kernel_size=(1, 1)),
        )

        self.pos_S = nn.Parameter(torch.randn(1, filts[0] // 3, filts[-1][-1]))
        self.pos_T = nn.Parameter(torch.randn(1, n_frames, filts[0]))

        self.GAT_layer_S = GraphAttentionLayer(filts[-1][-1],
                                               gat_dims[0],
                                               temperature=temperatures[0], size=size, layer=layer)
        self.GAT_layer_T = GraphAttentionLayer(filts[-1][-1],
                                               gat_dims[0],
                                               temperature=temperatures[1], size=size, layer=layer)

        self.branch1 = HSGALBranch_v2(gat_dims, temperatures, pool_ratios, size, layer=layer)
        self.branch2 = HSGALBranch_v2(gat_dims, temperatures, pool_ratios, size, layer=layer)
        self.branch3 = HSGALBranch_v2(gat_dims, temperatures, pool_ratios, size, layer=layer)
        self.branch4 = HSGALBranch_v2(gat_dims, temperatures, pool_ratios, size, layer=layer)
        self.branch5 = HSGALBranch_v2(gat_dims, temperatures, pool_ratios, size, layer=layer)
        self.branch6 = HSGALBranch_v2(gat_dims, temperatures, pool_ratios, size, layer=layer)
        self.branch7 = HSGALBranch_v2(gat_dims, temperatures, pool_ratios, size, layer=layer)
        self.branch8 = HSGALBranch_v2(gat_dims, temperatures, pool_ratios, size, layer=layer)

        self.pool_S = GraphPool(pool_ratios[0], gat_dims[0], 0.3, size=size, layer=layer)
        self.pool_T = GraphPool(pool_ratios[1], gat_dims[0], 0.3, size=size, layer=layer)

        out_features = 2
        in_features = 5 * gat_dims[1]
        if layer == 'Linear':
            self.out_layer = nn.Linear(in_features, out_features)
        elif "LinearPlus" in layer:
            self.out_layer = LinearPlus(in_features, out_features, factor=float(layer.replace("LinearPlus", "")))
            logger.error(layer)
            logger.error(float(layer.replace("LinearPlus", "")))
        else:
            kanlinear_args = {k: v for k, v in kwargs.items() if k not in ['layer', 'd_args', 'encoder', 'size', 'n_frames']}
            self.out_layer = KANLinear(in_features, out_features, **kanlinear_args)
        self.enc = encoder(filts=filts)

    def forward(self, x, Freq_aug=False):
        """Forward pass through the KAN-AASIST model.

        Args:
            x: Input tensor of shape (batch_size, seq_len, channels)
            Freq_aug: Whether to use frequency augmentation

        Returns:
            Model output for binary classification.
        """
        x = x + self.pos_T[:, :x.size(1), :]
        x = self.enc(x)
        # attention block assumes x is (batch, time, feature_dim)
        # Adapt attention block if needed for SSL features
        w = self.attention(x)
        w1 = F.softmax(w, dim=-1)
        m = torch.sum(x * w1, dim=-1)
        e_S = m.transpose(1, 2) + self.pos_S

        gat_S = self.GAT_layer_S(e_S)
        out_S = self.pool_S(gat_S)  # (#bs, #node, #dim)

        w2 = F.softmax(w, dim=-2)
        m1 = torch.sum(x * w2, dim=-2)

        e_T = m1.transpose(1, 2)

        gat_T = self.GAT_layer_T(e_T)
        out_T = self.pool_T(gat_T)

        out_T1, out_S1, master1 = self.branch1(out_T, out_S)
        out_T2, out_S2, master2 = self.branch2(out_T, out_S)
        out_T3, out_S3, master3 = self.branch3(out_T, out_S)
        out_T4, out_S4, master4 = self.branch4(out_T, out_S)
        out_T5, out_S5, master5 = self.branch5(out_T, out_S)
        out_T6, out_S6, master6 = self.branch6(out_T, out_S)
        out_T7, out_S7, master7 = self.branch7(out_T, out_S)
        out_T8, out_S8, master8 = self.branch8(out_T, out_S)

        out_T  = torch.amax(torch.stack([out_T1, out_T2, out_T3, out_T4, out_T5, out_T6, out_T7, out_T8]),     dim=0)
        out_S  = torch.amax(torch.stack([out_S1, out_S2, out_S3, out_S4, out_S5, out_S6, out_S7, out_S8]),     dim=0)
        master = torch.amax(torch.stack([master1, master2, master3, master4, master5, master6, master7, master8]), dim=0)

        T_max, _ = torch.max(torch.abs(out_T), dim=1)
        T_avg = torch.mean(out_T, dim=1)

        S_max, _ = torch.max(torch.abs(out_S), dim=1)
        S_avg = torch.mean(out_S, dim=1)

        last_hidden = torch.cat(
            [T_max, T_avg, S_max, S_avg, master.squeeze(1)], dim=1)

        last_hidden = self.drop(last_hidden)
        output = self.out_layer(last_hidden)

        return output


@ModelRegistry.register_aasist("aasist_trainable_fusion")
class AASIST_TrainableFusion(nn.Module):
    """AASIST model with trainable fusion layers."""

    def __init__(
        self,
        d_args={
            "architecture": "AASIST",
            "nb_samp": 64600,
            "filts": [512, [1, 32], [32, 32], [32, 64], [64, 64]],
            "gat_dims": [64, 32],
            "pool_ratios": [0.5, 0.5, 0.5, 0.5],
            "temperatures": [2.0, 2.0, 100.0, 100.0]
        },
        encoder=ConvNeXtEncoder,
        size=200,
        n_frames=400,
        layer_type="KANLinear",
        **kwargs
    ):
        super().__init__()

        layer = layer_type
        self.d_args = d_args
        filts = d_args["filts"]
        gat_dims = d_args["gat_dims"]
        pool_ratios = d_args["pool_ratios"]
        temperatures = d_args["temperatures"]
        enc_channels = filts[-1][-1]

        self.drop = nn.Dropout(0.5, inplace=True)
        self.drop_way = nn.Dropout(0.2, inplace=True)

        self.attention = nn.Sequential(
            nn.Conv2d(enc_channels, enc_channels * 2, kernel_size=(1, 1)),
            nn.SELU(inplace=True),
            nn.BatchNorm2d(enc_channels * 2),
            nn.Conv2d(enc_channels * 2, enc_channels, kernel_size=(1, 1)),
        )

        self.pos_S = nn.Parameter(torch.randn(1, filts[0] // 3, filts[-1][-1]))
        self.pos_T = nn.Parameter(torch.randn(1, n_frames, filts[0]))

        self.GAT_layer_S = GraphAttentionLayer(filts[-1][-1],
                                               gat_dims[0],
                                               temperature=temperatures[0], size=size, layer=layer)
        self.GAT_layer_T = GraphAttentionLayer(filts[-1][-1],
                                               gat_dims[0],
                                               temperature=temperatures[1], size=size, layer=layer)

        self.branch1 = HSGALBranch_v1(gat_dims, temperatures, pool_ratios, size, layer=layer)
        self.branch2 = HSGALBranch_v1(gat_dims, temperatures, pool_ratios, size, layer=layer)
        self.branch3 = HSGALBranch_v1(gat_dims, temperatures, pool_ratios, size, layer=layer)
        self.branch4 = HSGALBranch_v1(gat_dims, temperatures, pool_ratios, size, layer=layer)

        self.pool_S = GraphPool(pool_ratios[0], gat_dims[0], 0.3, size=size, layer=layer)
        self.pool_T = GraphPool(pool_ratios[1], gat_dims[0], 0.3, size=size, layer=layer)

        out_features = 2
        in_features = 5 * gat_dims[1]
        if layer == 'Linear':
            self.out_layer = nn.Linear(in_features, out_features)
        elif "LinearPlus" in layer:
            self.out_layer = LinearPlus(in_features, out_features, factor=float(layer.replace("LinearPlus", "")))
            logger.error(layer)
            logger.error(float(layer.replace("LinearPlus", "")))
        else:
            kanlinear_args = {k: v for k, v in kwargs.items() if k not in ['layer', 'd_args', 'encoder', 'size', 'n_frames']}
            self.out_layer = KANLinear(in_features, out_features, **kanlinear_args)
        self.enc = encoder(filts=filts)

        self.stream_combiner_T = nn.MultiheadAttention(embed_dim=gat_dims[1], num_heads=8, dropout=0.1, batch_first=True)
        self.stream_combiner_S = nn.MultiheadAttention(embed_dim=gat_dims[1], num_heads=8, dropout=0.1, batch_first=True)
        self.stream_combiner_master = nn.MultiheadAttention(embed_dim=gat_dims[1], num_heads=8, dropout=0.1, batch_first=True)

        self.norm_T = nn.LayerNorm(gat_dims[1])
        self.norm_S = nn.LayerNorm(gat_dims[1])
        self.norm_master = nn.LayerNorm(gat_dims[1])

    def forward(self, x, Freq_aug=False):
        """Forward pass through the KAN-AASIST model.

        Args:
            x: Input tensor of shape (batch_size, seq_len, channels)
            Freq_aug: Whether to use frequency augmentation

        Returns:
            Model output for binary classification.
        """
        x = x + self.pos_T[:, :x.size(1), :]
        x = self.enc(x)
        # attention block assumes x is (batch, time, feature_dim)
        # Adapt attention block if needed for SSL features
        w = self.attention(x)
        w1 = F.softmax(w, dim=-1)
        m = torch.sum(x * w1, dim=-1)
        e_S = m.transpose(1, 2) + self.pos_S

        gat_S = self.GAT_layer_S(e_S)
        out_S = self.pool_S(gat_S)  # (#bs, #node, #dim)

        w2 = F.softmax(w, dim=-2)
        m1 = torch.sum(x * w2, dim=-2)

        e_T = m1.transpose(1, 2)

        gat_T = self.GAT_layer_T(e_T)
        out_T = self.pool_T(gat_T)

        out_T1, out_S1, master1 = self.branch1(out_T, out_S)
        out_T2, out_S2, master2 = self.branch2(out_T, out_S)
        out_T3, out_S3, master3 = self.branch3(out_T, out_S)
        out_T4, out_S4, master4 = self.branch4(out_T, out_S)

        in_T  = torch.cat([out_T1, out_T2, out_T3, out_T4], dim=1)

        attn_T, _ = self.stream_combiner_T(in_T, in_T, in_T)

        out_T = self.norm_T(in_T + attn_T)

        in_S  = torch.cat([out_S1, out_S2, out_S3, out_S4], dim=1)
        attn_S, _ = self.stream_combiner_S(in_S, in_S, in_S)
        out_S = self.norm_S(in_S + attn_S)

        in_master = torch.cat([master1, master2, master3, master4], dim=1)
        attn_master, _ = self.stream_combiner_master(in_master, in_master, in_master)
        master = self.norm_master(in_master + attn_master)
        master = master.mean(dim=1, keepdim=True)

        T_max, _ = torch.max(torch.abs(out_T), dim=1)
        T_avg = torch.mean(out_T, dim=1)

        S_max, _ = torch.max(torch.abs(out_S), dim=1)
        S_avg = torch.mean(out_S, dim=1)

        last_hidden = torch.cat(
            [T_max, T_avg, S_max, S_avg, master.squeeze(1)], dim=1)

        last_hidden = self.drop(last_hidden)
        output = self.out_layer(last_hidden)

        return output


@ModelRegistry.register_aasist("aasist_mhsa")
class AASIST_MHSA(nn.Module):
    """AASIST model with graph attention layers."""

    def __init__(
        self,
        d_args={
            "architecture": "AASIST",
            "nb_samp": 64600,
            "filts": [512, [1, 32], [32, 32], [32, 64], [64, 64]],
            "gat_dims": [64, 32],
            "pool_ratios": [0.5, 0.5, 0.5, 0.5],
            "temperatures": [2.0, 2.0, 100.0, 100.0]
        },
        encoder=ConvNeXtEncoder,
        size=200,
        n_frames=400,
        layer_type="KANLinear",
        **kwargs
    ):
        super().__init__()
        print("HELLO FROM MHSA")

        layer = layer_type
        self.d_args = d_args
        filts = d_args["filts"]
        gat_dims = d_args["gat_dims"]
        pool_ratios = d_args["pool_ratios"]
        temperatures = d_args["temperatures"]
        enc_channels = filts[-1][-1]

        self.drop = nn.Dropout(0.5, inplace=True)
        self.drop_way = nn.Dropout(0.2, inplace=True)

        self.attention = nn.Sequential(
            nn.Conv2d(enc_channels, enc_channels * 2, kernel_size=(1, 1)),
            nn.SELU(inplace=True),
            nn.BatchNorm2d(enc_channels * 2),
            nn.Conv2d(enc_channels * 2, enc_channels, kernel_size=(1, 1)),
        )

        self.pos_S = nn.Parameter(torch.randn(1, filts[0] // 3, filts[-1][-1]))
        self.pos_T = nn.Parameter(torch.randn(1, n_frames, filts[0]))

        self.GAT_layer_S = GraphMHSALayer(
            filts[-1][-1],
            gat_dims[0],
            temperature=temperatures[0], size=size, layer=layer, attention_type="mhsa"
        )
        self.GAT_layer_T = GraphMHSALayer(
            filts[-1][-1],
            gat_dims[0],
            temperature=temperatures[1], size=size, layer=layer, attention_type="mhsa"
        )

        self.branch1 = HSGALBranch_v1(gat_dims, temperatures, pool_ratios, size, layer=layer, attention_type="mhsa")
        self.branch2 = HSGALBranch_v1(gat_dims, temperatures, pool_ratios, size, layer=layer, attention_type="mhsa")
        self.branch3 = HSGALBranch_v1(gat_dims, temperatures, pool_ratios, size, layer=layer, attention_type="mhsa")
        self.branch4 = HSGALBranch_v1(gat_dims, temperatures, pool_ratios, size, layer=layer, attention_type="mhsa")

        self.pool_S = GraphPool(pool_ratios[0], gat_dims[0], 0.3, size=size, layer=layer)
        self.pool_T = GraphPool(pool_ratios[1], gat_dims[0], 0.3, size=size, layer=layer)

        out_features = 2
        in_features = 5 * gat_dims[1]
        self.out_layer = nn.Linear(in_features, out_features)
        self.enc = encoder(filts=filts)

    def forward(self, x, Freq_aug=False):
        """Forward pass through the KAN-AASIST model.

        Args:
            x: Input tensor of shape (batch_size, seq_len, channels)
            Freq_aug: Whether to use frequency augmentation

        Returns:
            Model output for binary classification.
        """
        # print(x.shape)
        x = x + self.pos_T[:, :x.size(1), :]
        x = self.enc(x)
        # attention block assumes x is (batch, time, feature_dim)
        # Adapt attention block if needed for SSL features
        w = self.attention(x)
        w1 = F.softmax(w, dim=-1)
        m = torch.sum(x * w1, dim=-1)
        e_S = m.transpose(1, 2) + self.pos_S

        gat_S = self.GAT_layer_S(e_S)
        out_S = self.pool_S(gat_S)  # (#bs, #node, #dim)

        w2 = F.softmax(w, dim=-2)
        m1 = torch.sum(x * w2, dim=-2)

        e_T = m1.transpose(1, 2)

        gat_T = self.GAT_layer_T(e_T)
        out_T = self.pool_T(gat_T)

        out_T1, out_S1, master1 = self.branch1(out_T, out_S)
        out_T2, out_S2, master2 = self.branch2(out_T, out_S)
        out_T3, out_S3, master3 = self.branch3(out_T, out_S)
        out_T4, out_S4, master4 = self.branch4(out_T, out_S)

        out_T  = torch.amax(torch.stack([out_T1, out_T2, out_T3, out_T4]),     dim=0)
        out_S  = torch.amax(torch.stack([out_S1, out_S2, out_S3, out_S4]),     dim=0)
        master = torch.amax(torch.stack([master1, master2, master3, master4]), dim=0)

        T_max, _ = torch.max(torch.abs(out_T), dim=1)
        T_avg = torch.mean(out_T, dim=1)

        S_max, _ = torch.max(torch.abs(out_S), dim=1)
        S_avg = torch.mean(out_S, dim=1)

        last_hidden = torch.cat(
            [T_max, T_avg, S_max, S_avg, master.squeeze(1)], dim=1)

        last_hidden = self.drop(last_hidden)
        output = self.out_layer(last_hidden)

        return output