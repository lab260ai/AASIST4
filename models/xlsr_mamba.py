"""Trainable dual-column XLSR-Mamba backend (Xiao & Das; MIT upstream).

Reference: https://github.com/swagshaw/XLSR-Mamba at
10ec73810d24091028a2aa5454c8dfd1a239e441 (model.py, mamba_blocks.py).
144-wide projection, BN/SELU, 6 Mamba-v1 blocks per direction, RMSNorm,
attention pooling per direction, fusion and binary classifier.

Training adaptation: final normalization uses each direction's LAST mixer
output plus its residual. The upstream fused path accidentally substitutes
the stack input here, leaving both final mixers without loss gradients.
This explicitly corrected variant is trained from scratch, not a replica of
an already fine-tuned DF checkpoint. Mamba supplies its native dt/A init.
"""
import math
import sys
from pathlib import Path
import torch
from torch import nn
from .registry import ModelRegistry


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            value = x.float()
            value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.eps)
            value = value * self.weight.float()
        return value.to(x.dtype)


def mamba_class():
    # Optional isolated CUDA extension dependencies; no change to existing models.
    directory = Path(__file__).resolve().parents[1] / 'local/vendor/xlsr-backend-deps'
    if directory.exists() and str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    from mamba_ssm.modules.mamba_simple import Mamba
    return Mamba


class MambaResidualBlock(nn.Module):
    def __init__(self, dim, index, layers, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.norm = RMSNorm(dim)
        self.mixer = mamba_class()(d_model=dim,d_state=d_state,d_conv=d_conv,expand=expand,
                                   layer_idx=index,use_fast_path=True)
        # Upstream GPT-2-style residual scaling; preserve Mamba's special dt bias.
        for module in self.mixer.modules():
            if isinstance(module, nn.Linear) and module.bias is not None:
                if not getattr(module.bias, '_no_reinit', False):nn.init.zeros_(module.bias)
        nn.init.kaiming_uniform_(self.mixer.out_proj.weight, a=math.sqrt(5))
        with torch.no_grad():self.mixer.out_proj.weight.div_(math.sqrt(layers))

    def forward(self, x, residual=None):
        dtype=x.dtype
        residual=x.float() if residual is None else residual+x.float()
        x=self.norm(residual).to(dtype)
        return self.mixer(x),residual


@ModelRegistry.register_aasist('xlsr_mamba_dual')
class XLSRMambaBackend(nn.Module):
    def __init__(self,input_dim=1024,embedding_dim=144,layers_per_direction=6,
                 d_state=16,d_conv=4,expand=2,dropout=0.1):
        super().__init__()
        self.projection=nn.Linear(input_dim,embedding_dim)
        self.first_bn=nn.BatchNorm2d(1)
        self.selu=nn.SELU(inplace=True)
        args=dict(dim=embedding_dim,layers=layers_per_direction,d_state=d_state,d_conv=d_conv,expand=expand)
        self.forward_layers=nn.ModuleList([MambaResidualBlock(index=i,**args) for i in range(layers_per_direction)])
        self.backward_layers=nn.ModuleList([MambaResidualBlock(index=i,**args) for i in range(layers_per_direction)])
        self.norm_f=RMSNorm(embedding_dim)
        self.f_attention_pool=nn.Linear(embedding_dim,1)
        self.b_attention_pool=nn.Linear(embedding_dim,1)
        self.fusion=nn.Linear(2*embedding_dim,embedding_dim)
        self.dropout=nn.Dropout(dropout)
        self.classifier=nn.Linear(embedding_dim,2)

    def direction(self,x,layers,pool):
        residual=None
        for layer in layers:x,residual=layer(x,residual)
        features=self.norm_f(residual+x.float()).to(x.dtype)
        weights=torch.softmax(pool(features),dim=1)
        return (weights*features).sum(dim=1)

    def forward(self,features):
        x=self.projection(features)
        x=self.selu(self.first_bn(x.unsqueeze(1))).squeeze(1)
        x=self.dropout(x)
        forward=self.direction(x,self.forward_layers,self.f_attention_pool)
        backward=self.direction(x.flip(1),self.backward_layers,self.b_attention_pool)
        return self.classifier(self.dropout(self.fusion(torch.cat([forward,backward],dim=-1))))
