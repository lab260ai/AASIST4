#!/usr/bin/env python3
"""Six-GPU forward/backward/save/reload check before costly backend training."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from hydra.utils import instantiate
from omegaconf import OmegaConf
from utils.fsdp_precision import configure_fsdp_buffer_precision,prepare_fp32_batch_norm
from scripts.run_xlsr_backend_experiments import STATE,SSL_PATH,atomic_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--batch-size',type=int,default=32)
    args=p.parse_args()
    torch.set_num_threads(2)
    accelerator=Accelerator()
    set_seed(42)
    precision=configure_fsdp_buffer_precision(accelerator,'float32')
    cfg=OmegaConf.load(ROOT/f'configs/model/{args.config}.yaml')
    cfg.config.ssl_encoder.params.model_name_or_path=str(SSL_PATH)
    model=instantiate(cfg)
    bn_count=prepare_fp32_batch_norm(model)
    total=model.count_parameters()
    if accelerator.is_main_process:
        # Verify every SSL tensor against the original published checkpoint,
        # including the weight-norm key migration used by current transformers.
        source=torch.load(SSL_PATH/'pytorch_model.bin',map_location='cpu',weights_only=True,mmap=True)
        verified=0; fingerprint=hashlib.sha256()
        for name,tensor in model.ssl_encoder.model.state_dict().items():
            key=name.replace('parametrizations.weight.original0','weight_g').replace('parametrizations.weight.original1','weight_v')
            if key not in source:key='wav2vec2.'+key
            if key not in source:raise ValueError(f'SSL checkpoint key missing: {name}')
            if not torch.equal(tensor,source[key]):raise ValueError(f'SSL tensor differs from original pretrain: {name}')
            verified+=tensor.numel()
        for name,tensor in model.aasist.state_dict().items():
            fingerprint.update(name.encode());fingerprint.update(tensor.cpu().contiguous().numpy().tobytes())
        init=dict(verified_pretrained_ssl_elements=verified,backend_initial_sha256=fingerprint.hexdigest(),
                  pretrained_path=str(SSL_PATH),no_ssl_layer_weighting=not hasattr(model.ssl_encoder,'layer_logits'),
                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
        del source
        print(json.dumps(dict(initialization=init,parameters=total)),flush=True)
    else:init=None
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5)
    model,optimizer=accelerator.prepare(model,optimizer)
    audio=torch.randn(args.batch_size,64600,device=accelerator.device)*.1
    labels=torch.arange(args.batch_size,device=accelerator.device)%2
    losses=[];steps=[];last_gradients={}
    model.train();torch.cuda.reset_peak_memory_stats()
    for step in range(3):
        start=time.monotonic()
        with accelerator.autocast():
            logits=model(audio);loss=torch.nn.functional.cross_entropy(logits,labels)
        assert logits.shape==(args.batch_size,2) and torch.isfinite(loss)
        accelerator.backward(loss)
        # FSDP distributes parameter slices; aggregate checks over all ranks.
        names=[];norms=[]
        for name,param in model.named_parameters():
            if ('aasist.forward_layers.5.mixer.' in name or 'aasist.backward_layers.5.mixer.' in name):
                names.append(name);norms.append(param.grad.detach().float().abs().sum() if param.grad is not None else torch.zeros((),device=audio.device))
        if names:
            values=accelerator.reduce(torch.stack(norms),reduction='sum')
            assert torch.isfinite(values).all() and (values>0).all(),list(zip(names,values.tolist()))
            last_gradients=dict(zip(names,values.tolist()))
        norm=accelerator.clip_grad_norm_(model.parameters(),1.0)
        assert torch.isfinite(norm),norm
        optimizer.step();optimizer.zero_grad()
        torch.cuda.synchronize();steps.append(time.monotonic()-start)
        losses.append(accelerator.gather(loss.detach().reshape(1)).mean().item())
        if accelerator.is_main_process:print(json.dumps(dict(step=step,loss=losses[-1],seconds=steps[-1])),flush=True)
    for name,buffer in model.named_buffers():
        if 'running_mean' in name or 'running_var' in name:
            assert buffer.dtype==torch.float32 and torch.isfinite(buffer).all(),name
    model.eval()
    with torch.no_grad(),accelerator.autocast():expected=model(audio).detach()
    checkpoint=STATE/f'smoke_checkpoint_{args.config}'
    accelerator.save_state(str(checkpoint),safe_serialization=False)
    accelerator.load_state(str(checkpoint),load_kwargs={'weights_only':False})
    with torch.no_grad(),accelerator.autocast():actual=model(audio).detach()
    torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-5)
    memory=accelerator.gather(torch.tensor([torch.cuda.max_memory_allocated()/1e9],device=audio.device)).tolist()
    if accelerator.is_main_process:
        report=dict(status='passed',config=args.config,world_size=accelerator.num_processes,
                    batch_size_per_gpu=args.batch_size,input_samples=64600,initialization=init,parameters=total,
                    losses=losses,step_seconds=steps,peak_allocated_gb_per_rank=memory,
                    final_mamba_layer_gradient_sums=last_gradients,batchnorm_modules=bn_count,
                    precision=precision,checkpoint_roundtrip='passed',
                    source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                        [ROOT/'models/nes2net.py',ROOT/'models/xlsr_mamba.py',ROOT/f'configs/model/{args.config}.yaml']})
        atomic_json(STATE/f'smoke_{args.config}.json',report)
        print(json.dumps(report),flush=True)
    accelerator.end_training()


if __name__=='__main__':main()
