"""Two-GPU integration check for every SSL policy before queuing long runs."""
from pathlib import Path
import importlib.util
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision
import models.wrappers

spec = importlib.util.spec_from_file_location('ssl_policy_tests', ROOT / 'tests/test_ssl_training.py')
fixture = importlib.util.module_from_spec(spec); spec.loader.exec_module(fixture)


def main():
    torch.set_num_threads(1)
    rank = int(os.environ['LOCAL_RANK']); torch.cuda.set_device(rank)
    dist.init_process_group('nccl', device_id=torch.device('cuda', rank))
    for kind in ('xlsr', 'bert'):
        for mode in ('lora', 'last_half', 'first_half', 'last_layer', 'frozen'):
            torch.manual_seed(7)
            base = fixture.make_tiny_model(kind, mode).cuda(rank)
            model = FSDP(base, device_id=rank, use_orig_params=True,
                         mixed_precision=MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16, buffer_dtype=torch.bfloat16))
            optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.001)
            model.train()
            for _ in range(2):
                optimizer.zero_grad()
                inputs = fixture.tiny_inputs(kind, torch.device('cuda', rank))
                out = model(inputs)
                loss = torch.nn.functional.cross_entropy(out.float(), torch.tensor([0, 1], device=rank))
                assert torch.isfinite(loss)
                loss.backward(); optimizer.step()
                for name, parameter in model.named_parameters():
                    if not parameter.requires_grad:assert parameter.grad is None, name
                    elif parameter.grad is not None:assert torch.isfinite(parameter.grad).all(), name
            dist.barrier()
            if rank == 0:print(f'PASS FSDP BF16 {kind} {mode}', flush=True)
            del optimizer, model, base
            torch.cuda.empty_cache()
    dist.destroy_process_group()


if __name__ == '__main__':main()
