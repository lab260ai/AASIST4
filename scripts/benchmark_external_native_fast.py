#!/usr/bin/env python3
"""GPU parity and timing against the literal author implementation."""
import argparse
import json
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.external_native import load_model, load_waveform, author_extractor
from evaluation.external_native_fast_ops import enable_fast_attention, enable_df_batches, infer_batch, preserve_convolution_rounding
from scripts.external_native_common import JOBS, STATE, atomic_json, timestamp, file_hash


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--job', type=int, required=True)
    p.add_argument('--count', type=int, default=32)
    p.add_argument('--long', action='store_true')
    p.add_argument('--fast-linear', action='store_true')
    args = p.parse_args()
    import torch
    import pandas as pd
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    job = JOBS[args.job-1]
    model, meta = load_model(job, 'cuda')
    extractor = author_extractor(job) if job['family'] == 'df_arena' else None
    manifest = json.loads((STATE/'manifest.json').read_text())
    examples = []
    for d in manifest['datasets']:
        f = pd.read_csv(d['annot_path'])
        for _, r in pd.concat([part.sample(min(len(part), max(2,args.count//52)), random_state=20261202)
                               for _,part in f.groupby('label')]).iterrows():
            try:
                w, dur = load_waveform(r.audio_path, job['family'], extractor)
            except Exception:
                continue
            if dur <= 60:
                examples.append((r.audio_path,w,dur))
    examples = examples[:args.count]
    with torch.no_grad():
        def original(w):
            x = w.to('cuda')
            return (model(x,inference=True) if job['family']=='antideepfake' else model(x)).float().cpu()
        original(examples[0][1]); torch.cuda.synchronize()
        start = time.monotonic()
        references=[]; reference_times=[]
        for _,w,_ in examples:
            t=time.monotonic(); references.append(original(w)); reference_times.append(time.monotonic()-t)
        ref = torch.cat(references); torch.cuda.synchronize()
        seconds = time.monotonic()-start
        if job['family']=='antideepfake':enable_fast_attention(model)
        else:
            enable_df_batches(model)
            preserve_convolution_rounding(model)
        if args.fast_linear:
            from evaluation.external_native_fast_linear import install_fast_linear
            install_fast_linear()
            infer_batch(model,[examples[0][1]],job['family'],'cuda')
            torch.cuda.synchronize()
        start = time.monotonic()
        fast = torch.cat([infer_batch(model,[w],job['family'],'cuda')[0] for _,w,_ in examples])
        torch.cuda.synchronize(); fastseconds = time.monotonic()-start
        error = (ref-fast).abs()
        prob_error = (ref.softmax(1)-fast.softmax(1)).abs().max().item()
        torch.testing.assert_close(ref,fast,atol=3e-4,rtol=3e-4)
        assert prob_error < 1e-4, prob_error
        result = dict(job=args.job, profile=job['profile'], updated_at=timestamp(), samples=len(examples),
            metadata=meta, precision='float32', matmul_allow_tf32=False,
            ops_sha256=file_hash(ROOT/'evaluation/external_native_fast_ops.py'),
            linear_backend='tf32x3' if args.fast_linear else 'torch_fp32',
            linear_sha256=file_hash(ROOT/'evaluation/external_native_fast_linear.py'),
            max_logit_abs_error=error.max().item(), max_probability_abs_error=prob_error,
            original_seconds=seconds, fast_single_seconds=fastseconds,
            examples=[dict(path=path,samples=w.numel(),duration=dur,reference=r.tolist(),fast=f.tolist())
                      for (path,w,dur),r,f in zip(examples,ref,fast)], batches=[])
        for size in [1,2,4,8,16]:
            waves = [examples[i%len(examples)][1] for i in range(size)]
            expected = ref[[i%len(examples) for i in range(size)]]
            torch.cuda.reset_peak_memory_stats()
            infer_batch(model,waves,job['family'],'cuda'); torch.cuda.synchronize()
            start=time.monotonic()
            for _ in range(3):out,_=infer_batch(model,waves,job['family'],'cuda')
            torch.cuda.synchronize(); elapsed=(time.monotonic()-start)/3
            torch.testing.assert_close(out,expected,atol=3e-4,rtol=3e-4)
            perr=(out.softmax(1)-expected.softmax(1)).abs().max().item()
            assert perr < 1e-4, perr
            result['batches'].append(dict(size=size,seconds=elapsed,audio_per_second=size/elapsed,
                author_single_seconds=sum(reference_times[i%len(examples)] for i in range(size)),
                speedup=sum(reference_times[i%len(examples)] for i in range(size))/elapsed,
                max_probability_abs_error=perr,max_logit_abs_error=(out-expected).abs().max().item(),
                peak_allocated_gb=torch.cuda.max_memory_allocated()/1e9))
            print(json.dumps(result['batches'][-1]),flush=True)
        mixed = torch.cat([infer_batch(model,[w for _,w,_ in examples[i:i+8]],job['family'],'cuda')[0]
                           for i in range(0,len(examples),8)])
        torch.testing.assert_close(ref,mixed,atol=3e-4,rtol=3e-4)
        result['mixed_max_probability_abs_error']=(ref.softmax(1)-mixed.softmax(1)).abs().max().item()
        result['mixed_max_logit_abs_error']=(ref-mixed).abs().max().item()
        assert result['mixed_max_probability_abs_error'] < 1e-4
        result['status']='passed'
        atomic_json(STATE/f'fast_benchmark_{args.job:02d}.json',result)
        print(json.dumps({k:v for k,v in result.items() if k not in ('examples','metadata')}),flush=True)
        if args.long:
            d=next(d for d in manifest['datasets'] if d['subset']=='hds')
            row=pd.read_csv(d['annot_path']).iloc[620]
            w,dur=load_waveform(row.audio_path,job['family'],extractor)
            print(f'LONG start {dur:.3f}s {w.shape}',flush=True)
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            start=time.monotonic()
            out,prob=infer_batch(model,[w],job['family'],'cuda')
            torch.cuda.synchronize()
            atomic_json(STATE/f'fast_long_{args.job:02d}.json',dict(path=row.audio_path,duration=dur,
                seconds=time.monotonic()-start,logits=out.tolist(),probabilities=prob.tolist(),
                peak_allocated_gb=torch.cuda.max_memory_allocated()/1e9,status='passed'))
            print((STATE/f'fast_long_{args.job:02d}.json').read_text(),flush=True)

if __name__=='__main__':main()
