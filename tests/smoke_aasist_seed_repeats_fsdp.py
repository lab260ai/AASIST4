"""Six-GPU capacity and numerical check for the actual two seeded-run models."""
from pathlib import Path
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from torch import nn
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from accelerate.utils import set_seed
import models
from utils.fsdp_precision import prepare_fp32_batch_norm

STATE = ROOT / 'model-experiments/aasist_seed_repeats_20261121'
SNAPSHOTS = {
    'aasist1_xlsr300m': '/data/home/maslov/.cache/huggingface/hub/models--facebook--wav2vec2-xls-r-300m/snapshots/1a640f32ac3e39899438a2931f9924c02f080a54',
    'aasist4_w2vbert_weighted': str(ROOT / 'local/checkpoints/huggingface_ssl_adaptation/hub/models--facebook--w2v-bert-2.0/snapshots/da985ba0987f70aaeb84a80f2851cfac8c697a7b'),
}


def main():
    rank = int(os.environ['LOCAL_RANK'])
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl', device_id=torch.device('cuda', rank))
    results = []
    for name, snapshot in SNAPSHOTS.items():
        set_seed(42)
        with initialize_config_dir(config_dir=str(ROOT / 'configs'), version_base='1.1'):
            cfg = compose(config_name='config', overrides=[f'model={name}'])
        cfg.model.config.ssl_encoder.params.model_name_or_path = snapshot
        base = instantiate(cfg.model)
        bn_count = prepare_fp32_batch_norm(base)
        assert all(p.requires_grad for p in base.parameters())
        counts = base.count_parameters(trainable_only=True)
        torch.cuda.reset_peak_memory_stats()
        model = FSDP(base, device_id=rank, use_orig_params=True, mixed_precision=MixedPrecision(
            param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16, buffer_dtype=torch.float32))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
        model.train()
        losses = []
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            audio = torch.randn(32, 64400, device=rank)
            inputs = base.ssl_encoder.extract_feats(audio) if hasattr(base.ssl_encoder, 'extract_feats') else audio
            with torch.autocast('cuda', dtype=torch.bfloat16):
                outputs = model(inputs)
                loss = nn.functional.cross_entropy(outputs.float(), torch.arange(32, device=rank) % 2)
            assert torch.isfinite(loss)
            loss.backward()
            norm = model.clip_grad_norm_(1.)
            assert torch.isfinite(norm)
            optimizer.step()
            losses.append(float(loss.detach()))
            for module in base.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    assert module.running_mean.dtype == torch.float32
                    assert module.running_var.dtype == torch.float32
                    assert torch.isfinite(module.running_var).all()
        row = {'model': name, 'trainable_parameters': counts, 'batch_size_per_gpu': 32,
               'buffer_dtype': 'float32', 'batchnorm_compute_dtype': 'float32',
               'batchnorm_modules': bn_count, 'losses_rank0': losses,
               'peak_memory_mib': torch.cuda.max_memory_allocated() / 2**20}
        peaks = [None] * dist.get_world_size()
        dist.all_gather_object(peaks, row['peak_memory_mib'])
        row['peak_memory_mib_all_ranks'] = peaks
        if rank == 0:
            print('PASS', json.dumps(row), flush=True)
            results.append(row)
        del optimizer, model, base, inputs, audio, outputs, loss
        torch.cuda.empty_cache()
        dist.barrier()
    if rank == 0:
        STATE.mkdir(parents=True, exist_ok=True)
        (STATE / 'fsdp_preflight.json').write_text(json.dumps(results, indent=2) + '\n')
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
