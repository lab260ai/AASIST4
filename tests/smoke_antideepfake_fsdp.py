"""Native AntiDeepfake inference under the same FSDP/BF16 evaluation policy."""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, MixedPrecision
from models.antideepfake import AntiDeepfakeDetector

STATE = ROOT / 'model-experiments/separate_test_queues_20261129'


def main():
    rank = int(os.environ['LOCAL_RANK']); torch.cuda.set_device(rank); torch.set_num_threads(1)
    dist.init_process_group('nccl', device_id=torch.device('cuda', rank))
    path = STATE / 'antideepfake_tiny_config.json'
    if rank == 0:
        path.write_text(json.dumps({'codevector_dim':16, 'conv_bias':True, 'num_hidden_layers':2,
            'hidden_size':32, 'intermediate_size':64, 'num_attention_heads':2}))
    dist.barrier(); torch.manual_seed(7)
    base = AntiDeepfakeDetector(str(path)).cuda(rank).eval()
    audio = torch.randn(2, 4000, device=rank)
    normalized = base.ssl_encoder.extract_feats(audio)
    torch.testing.assert_close(normalized.mean(-1), torch.zeros(2, device=rank), atol=1e-6, rtol=0)
    with torch.no_grad():
        expected = base(normalized).float()
    model = FSDP(base, device_id=rank, use_orig_params=True, mixed_precision=MixedPrecision(
        param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16, buffer_dtype=torch.float32))
    model.eval()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        actual = model(normalized).float()
    assert actual.shape == (2, 2) and torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=.03, atol=.01)
    dist.barrier()
    if rank == 0:
        result = {'native_fairseq_inference':True,'fsdp_bf16_params_fp32_buffers':True,
            'waveform_layernorm':True,'raw_logits_shape':[2,2],
            'max_fp32_bf16_logit_difference':float((actual-expected).abs().max()),
            'note':'Reduced-size architecture numerical probe; full published weights validated separately by strict names/shapes/SHA256'}
        (STATE / 'antideepfake_inference_probe.json').write_text(json.dumps(result,indent=2)+'\n')
        print('PASS native AntiDeepfake FSDP inference',json.dumps(result),flush=True)
    dist.destroy_process_group()


if __name__ == '__main__': main()
