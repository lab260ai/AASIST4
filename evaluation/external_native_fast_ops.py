"""Inference-only execution optimizations; pinned author sources stay unchanged.

AntiDeepfake: do not return unused attention matrices (PyTorch SDPA).
DF Arena: remove only the extra singleton introduced by the author's unbatched
forward, so that its otherwise batch-aware backbone accepts a batch of windows.
No change to waveform preprocessing, weights, pooling or FP32 precision.
"""
from functools import partial


def enable_fast_attention(model):
    count = 0
    for module in model.modules():
        if (type(module).__name__ == 'MultiheadAttention' and
                type(module).__module__.startswith('fairseq.')):
            if module.training:
                raise ValueError('Fast attention is inference-only')
            module.forward = partial(module.forward, need_weights=False)
            count += 1
    if not count:
        raise ValueError('No native fairseq attention modules found')
    return count


def enable_df_batches(model):
    def batch_input(module, args):
        x, *rest = args
        if x.ndim == 3:
            if x.shape[0] != 1:
                raise ValueError('Unexpected author batch shape')
            x = x.squeeze(0)
        if x.ndim != 2:
            raise ValueError('Expected (batch, samples) SSL input')
        return (x, *rest)
    return model.ssl_model.register_forward_pre_hook(batch_input)


def infer_batch(model, waves, family, device):
    import torch
    # Variable lengths use the SSL padding mask AND per-utterance valid-frame pooling.
    lengths = [wave.shape[-1] for wave in waves]
    with torch.no_grad():
        if family == 'antideepfake' and len(waves) > 1:
            ssl = model.m_ssl.model
            enc = ssl.encoder
            if ssl.cfg.extractor_mode != 'layer_norm' or ssl.input_quantizer or model.loss != 'softmax':
                raise ValueError('Batches require the verified XLS-R layer-norm/softmax architecture')
            # Keep every convolution at exactly the author's batch-1 shape.
            # cuDNN may otherwise choose TF32 kernels with different rounding.
            # Only pack after positional convolution; key masks protect valid
            # frames through every transformer layer, and pooling excludes padding.
            sequences = []
            for wave in waves:
                x = wave.reshape(1, -1).to(device=device, dtype=torch.float32)
                x = ssl.feature_extractor(x).transpose(1, 2)
                x = ssl.layer_norm(x)
                if ssl.post_extract_proj is not None:
                    x = ssl.post_extract_proj(x)
                x = ssl.dropout_input(x)
                x = x + enc.pos_conv(x.transpose(1, 2)).transpose(1, 2)
                if not enc.layer_norm_first:
                    x = enc.layer_norm(x)
                sequences.append(x[0])
            lens = torch.tensor([x.shape[0] for x in sequences], device=device)
            x = torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True)
            mask = torch.arange(x.shape[1], device=device)[None, :] >= lens[:, None]
            x = x.transpose(0, 1)
            for layer in enc.layers:
                x, _ = layer(x, self_attn_padding_mask=mask, need_weights=False)
            x = x.transpose(0, 1)
            if enc.layer_norm_first:
                x = enc.layer_norm(x)
            pooled = torch.cat([model.adap_pool1d(x[i, :n].T.unsqueeze(0)).flatten(1)
                                for i, n in enumerate(lens.tolist())])
            out = model.proj_fc(pooled)
        else:
            x = torch.stack([w.reshape(-1) for w in waves]).to(device=device, dtype=torch.float32)
            out = model(x, inference=True) if family == 'antideepfake' else model(x)
        logits = out.detach().float().cpu()
        if logits.shape != (len(waves), 2) or not torch.isfinite(logits).all():
            raise ValueError('Invalid batched model output')
        return logits, torch.softmax(logits, dim=1)


def preserve_convolution_rounding(model):
    """DF Arena's fixed-length windows: retain author batch-1 cuDNN kernels."""
    import torch
    def independent(original, x):
        if x.shape[0] == 1:
            return original(x)
        return torch.cat([original(item.unsqueeze(0)) for item in x], dim=0)
    count = 0
    for module in model.modules():
        if isinstance(module, (torch.nn.Conv1d, torch.nn.Conv2d)):
            module.forward = partial(independent, module.forward)
            count += 1
    return count
