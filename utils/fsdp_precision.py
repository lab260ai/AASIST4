"""Explicit buffer precision for FSDP1, independent of parameter precision."""
from dataclasses import replace
from types import MethodType

import torch
from torch import nn
import torch.nn.functional as F


def _batch_norm_forward_float32(module, inputs):
    """Match BatchNorm.forward while also casting FSDP's BF16 affine tensors.

    cuDNN BatchNorm2d backward rejects BF16 affine tensors with FP32 running
    statistics. Functional casts preserve gradients to the sharded parameters.
    """
    module._check_input_dim(inputs)
    factor = 0.0 if module.momentum is None else module.momentum
    if module.training and module.track_running_stats and module.num_batches_tracked is not None:
        module.num_batches_tracked.add_(1)
        factor = 1.0 / float(module.num_batches_tracked) if module.momentum is None else module.momentum
    use_batch = module.training or (module.running_mean is None and module.running_var is None)
    mean = module.running_mean if not module.training or module.track_running_stats else None
    variance = module.running_var if not module.training or module.track_running_stats else None
    if any(t is not None and t.dtype != torch.float32 for t in (mean, variance)):
        raise RuntimeError('FP32 BatchNorm requires FSDP buffer_dtype=torch.float32')
    with torch.autocast(device_type=inputs.device.type, enabled=False):
        output = F.batch_norm(inputs.float(), mean, variance,
            module.weight.float() if module.weight is not None else None,
            module.bias.float() if module.bias is not None else None,
            use_batch, factor, module.eps)
    return output.to(inputs.dtype)


def prepare_fp32_batch_norm(model):
    """Opt in without changing module/parameter names or checkpoint format."""
    count = 0
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            if isinstance(module, nn.SyncBatchNorm):
                raise ValueError('FP32 BatchNorm adapter does not implement SyncBatchNorm')
            for name in ('running_mean', 'running_var'):
                value = getattr(module, name)
                if value is not None:
                    setattr(module, name, value.float())
            module.forward = MethodType(_batch_norm_forward_float32, module)
            count += 1
    return count


def configure_fsdp_buffer_precision(accelerator, requested=None):
    """Keep legacy policies intact unless a run explicitly requests FP32 buffers.

    Root-only FSDP does not automatically exclude BatchNorm from mixed precision.
    BF16 parameters can coexist with FP32 running_mean/running_var buffers.
    Call before accelerator.prepare(), for training and evaluation alike.
    """
    if requested is None:
        return None
    if requested != "float32":
        raise ValueError("fsdp_buffer_dtype must be null or 'float32'")
    plugin = getattr(accelerator.state, "fsdp_plugin", None)
    if plugin is None:
        return None
    policy = plugin.mixed_precision_policy
    if policy is None or not hasattr(policy, "buffer_dtype"):
        raise ValueError("Explicit buffer precision requires an FSDP1 MixedPrecision policy")
    plugin.mixed_precision_policy = replace(policy, buffer_dtype=torch.float32)
    return {
        name: str(getattr(plugin.mixed_precision_policy, name))
        for name in ("param_dtype", "reduce_dtype", "buffer_dtype")
    }
