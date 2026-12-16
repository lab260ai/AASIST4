"""Two-GPU regression: root FSDP must retain FP32 BatchNorm EMA buffers."""
from pathlib import Path
from types import SimpleNamespace
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from torch import nn
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision
from utils.fsdp_precision import configure_fsdp_buffer_precision


def main():
    torch.set_num_threads(1)
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    plugin = SimpleNamespace(mixed_precision_policy=MixedPrecision(
        param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16, buffer_dtype=torch.bfloat16))
    accelerator = SimpleNamespace(state=SimpleNamespace(fsdp_plugin=plugin))
    original = plugin.mixed_precision_policy
    assert configure_fsdp_buffer_precision(accelerator, None) is None
    assert plugin.mixed_precision_policy is original
    precision = configure_fsdp_buffer_precision(accelerator, "float32")
    assert precision == {"param_dtype": "torch.bfloat16", "reduce_dtype": "torch.bfloat16",
                         "buffer_dtype": "torch.float32"}

    torch.manual_seed(7)
    bn = nn.BatchNorm1d(4).cuda(rank)
    base = nn.Sequential(bn, nn.Linear(4, 2).cuda(rank))
    model = FSDP(base, device_id=rank, use_orig_params=True,
                 mixed_precision=plugin.mixed_precision_policy)
    reference = nn.BatchNorm1d(4).cuda(rank)
    generator = torch.Generator(device=f"cuda:{rank}").manual_seed(91 + rank)
    optimizer = torch.optim.SGD(model.parameters(), lr=.001)
    model.train()
    for _ in range(256):
        x = (torch.randn(16, 4, device=rank, generator=generator) * .2 + .7).bfloat16()
        with torch.no_grad(): reference(x.float())
        optimizer.zero_grad()
        loss = model(x).float().square().mean()
        assert torch.isfinite(loss)
        loss.backward(); optimizer.step()
        assert bn.running_mean.dtype == torch.float32
        assert bn.running_var.dtype == torch.float32
    torch.testing.assert_close(bn.running_mean, reference.running_mean, rtol=2e-5, atol=2e-7)
    torch.testing.assert_close(bn.running_var, reference.running_var, rtol=2e-5, atol=2e-7)
    assert not torch.equal(bn.running_mean, bn.running_mean.bfloat16().float())
    model.eval()
    with torch.no_grad(): assert torch.isfinite(model(x)).all()
    assert bn.running_mean.dtype == torch.float32
    dist.barrier()
    if rank == 0: print("PASS root FSDP: BF16 parameters, FP32 BatchNorm EMA, train/eval finite", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__": main()
