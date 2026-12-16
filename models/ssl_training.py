"""Opt-in SSL trainability policies and native attention LoRA adapters.

LoRA follows W x + (alpha/r) B A x, with frozen W and zero-initialized B.
Reference: https://arxiv.org/abs/2106.09685
No policy is applied to existing model configurations unless explicitly set.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    def __init__(self, base_layer, rank=16, alpha=32, dropout=0.05):
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError('LoRA requires a Linear projection')
        if rank <= 0 or alpha <= 0 or not 0 <= dropout < 1:
            raise ValueError('Invalid LoRA rank, alpha or dropout')
        self.base_layer = base_layer
        self.base_layer.requires_grad_(False)
        self.in_features, self.out_features = base_layer.in_features, base_layer.out_features
        self.rank, self.alpha, self.scaling = int(rank), float(alpha), float(alpha) / rank
        self.lora_dropout = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(base_layer.weight.new_empty(rank, self.in_features))
        self.lora_B = nn.Parameter(base_layer.weight.new_zeros(self.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self):
        return self.base_layer.weight

    @property
    def bias(self):
        return self.base_layer.bias

    def forward(self, inputs):
        delta = F.linear(F.linear(self.lora_dropout(inputs), self.lora_A), self.lora_B)
        return self.base_layer(inputs) + delta * self.scaling


def configure_ssl_training(model, policy):
    """Freeze SSL except the requested blocks/adapters; train the rest by default.

    Block indices follow signal flow: first_half is the input-side half,
    last_half is the output-side half. Frontend/projection/positional parameters
    outside the selected encoder blocks remain frozen in these partial modes.
    Frozen modules stay in eval mode, including BatchNorm buffers. Trainable
    blocks (or LoRA dropout) and the head retain training mode.
    """
    policy = dict(policy)
    mode = policy.get('mode', 'full')
    valid = {'full', 'first_half', 'last_half', 'last_layer', 'frozen', 'lora'}
    if mode not in valid:raise ValueError(f'Unknown SSL training mode: {mode}')
    ssl = model.ssl_encoder
    layers = ssl.model.encoder.layers
    size = len(layers)
    if not size:raise ValueError('SSL encoder has no layers')
    model.requires_grad_(True)
    ssl.requires_grad_(False)
    train_head = bool(policy.get('train_head', True))
    if not train_head:
        for parameter in model.parameters():parameter.requires_grad_(False)
    selected, targets = [], []
    if mode == 'full':
        ssl.requires_grad_(True); selected = list(range(size))
    elif mode in ('first_half', 'last_half', 'last_layer'):
        if mode != 'last_layer' and size % 2:
            raise ValueError(f'Half-layer experiment requires an even layer count: {size}')
        selected = (list(range(size // 2)) if mode == 'first_half' else
                    list(range(size // 2, size)) if mode == 'last_half' else [size - 1])
        for index in selected:layers[index].requires_grad_(True)
    elif mode == 'lora':
        settings = dict(policy.get('lora', {}))
        suffixes = set(settings.pop('target_modules', ['q_proj', 'v_proj', 'linear_q', 'linear_v']))
        for index, layer in enumerate(layers):
            matched = 0
            for name, module in list(layer.named_modules()):
                if not isinstance(module, nn.Linear) or name.rsplit('.', 1)[-1] not in suffixes:continue
                parent_name, _, leaf = name.rpartition('.')
                parent = layer.get_submodule(parent_name) if parent_name else layer
                setattr(parent, leaf, LoRALinear(module, **settings))
                targets.append(f'encoder.layers.{index}.{name}'); matched += 1
            if matched != 2:
                raise ValueError(f'Expected query/value projections in block {index}, found {matched}')
    # Avoid forcing gradients on a frozen XLS-R convolutional frontend.
    frontend = getattr(ssl.model, 'feature_extractor', None)
    if mode != 'full' and hasattr(frontend, '_freeze_parameters'):
        frontend._freeze_parameters()
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model.ssl_training_summary = {
        'mode': mode, 'train_head': train_head, 'encoder_layers': size,
        'trainable_encoder_layer_indices_zero_based': selected,
        'lora_projections': targets, 'lora': dict(policy.get('lora', {})) if mode == 'lora' else None,
        'total_parameters': total, 'trainable_parameters': trainable,
        'trainable_fraction': trainable / total,
        'trainable_ssl_parameters': sum(p.numel() for p in ssl.parameters() if p.requires_grad),
        'trainable_parameter_names': [name for name, p in model.named_parameters() if p.requires_grad],
    }
    if not trainable:raise ValueError('Policy leaves no trainable parameters')
    model.train(model.training)
    return model


def apply_ssl_training_modes(model):
    """Keep frozen conformer BatchNorm statistics frozen across model.train()."""
    summary = model.ssl_training_summary
    ssl = model.ssl_encoder
    if summary['mode'] == 'full':
        ssl.train(True)
        return
    ssl.eval()
    for index in summary['trainable_encoder_layer_indices_zero_based']:
        ssl.model.encoder.layers[index].train(True)
    if summary['mode'] == 'lora':
        for module in ssl.modules():
            if isinstance(module, LoRALinear):module.lora_dropout.train(True)
