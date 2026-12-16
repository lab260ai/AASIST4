"""Isolate running-statistics quantization on identical cached head inputs."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from torch import nn
from hydra.utils import instantiate
from omegaconf import OmegaConf
import models
from scripts.diagnose_frozen_ssl import metric, STATE, OUT


def main():
    torch.set_num_threads(2); torch.manual_seed(12)
    s = json.loads((STATE / 'status.json').read_text()); run = Path(s['output_directory'])
    cfg = OmegaConf.load(run / '.hydra/config.yaml'); best = json.loads((run / 'checkpoints/best.json').read_text())
    cfg.model.config.ssl_encoder.params.model_name_or_path = '/data/home/maslov/.cache/huggingface/hub/models--facebook--wav2vec2-xls-r-300m/snapshots/1a640f32ac3e39899438a2931f9924c02f080a54'
    model = instantiate(cfg.model)
    checkpoint = torch.load(run / 'checkpoints' / best['checkpoint'] / 'pytorch_model_fsdp.bin', map_location='cpu', weights_only=False, mmap=True)
    model.load_state_dict({k.removeprefix('_orig_mod.'):v for k,v in checkpoint.items()}); del checkpoint
    model.to('cuda:5'); model.train()
    train = torch.load(OUT / 'train_clean_features.pt', weights_only=False)
    val = torch.load(OUT / 'validation_features.pt', weights_only=False)
    modules = [(name, m) for name, m in model.named_modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    stats = {name: [] for name,m in modules}
    handles = []
    for name,m in modules:
        def hook(module, inputs, name=name):
            x = inputs[0].detach().float(); dims = (0,) + tuple(range(2,x.ndim))
            stats[name].append((x.mean(dims).cpu(), x.var(dims, unbiased=True).cpu()))
        handles.append(m.register_forward_pre_hook(hook))
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for chunk in train['features'].split(32):model.aasist(model.bridge(chunk.to('cuda:5')))
    for h in handles:h.remove()
    means = torch.stack([torch.cat([stats[name][i][0] for name,m in modules]) for i in range(8)])
    variances = torch.stack([torch.cat([stats[name][i][1] for name,m in modules]) for i in range(8)])
    report = {'note': 'Same weights, same per-batch statistics, same validation inputs; only running-stat storage precision differs', 'simulated_bn_updates':25000,'cases':{}}
    for dtype in (torch.float32, torch.bfloat16):
        mean = torch.zeros(means.shape[1],dtype=dtype); var = torch.ones_like(mean)
        for i in range(25000):
            mean = (.9 * mean.float() + .1 * means[i % 8]).to(dtype)
            var = (.9 * var.float() + .1 * variances[i % 8]).to(dtype)
        offset=0
        for name,m in modules:
            n=m.num_features
            m.running_mean.copy_(mean[offset:offset+n].to(m.running_mean.device))
            m.running_var.copy_(var[offset:offset+n].to(m.running_var.device));offset+=n
        model.eval();outputs=[]
        with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
            for chunk in val['features'].split(32):outputs.append(model.aasist(model.bridge(chunk.to('cuda:5'))).float().cpu())
        result=metric(torch.cat(outputs),val['labels'].numpy());report['cases'][str(dtype)]=result
        print(str(dtype),json.dumps(result),flush=True)
    (OUT/'bn_precision.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
