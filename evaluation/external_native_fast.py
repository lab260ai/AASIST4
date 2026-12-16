#!/usr/bin/env python3
"""Resumable batched evaluator; execution lineage is in execution_fast.json.

Original waveform loading, labels, output schemas and shard ownership are reused.
Only transformer batching/unused attention output change (GPU parity required).
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
import itertools
import json
import os
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.external_native import (FIELDS, load_model, load_waveform, author_extractor,
                                        resume_count)
from evaluation.external_native_fast_ops import (enable_fast_attention, enable_df_batches,
                                                preserve_convolution_rounding, infer_batch)
from scripts.external_native_common import STATE, JOBS, atomic_json, timestamp, label, file_hash


def batches(items, max_batch, sample_budget):
    """Sort within a bounded window; return outputs later in source row order."""
    valid = sorted((i for i in items if i[3] is None), key=lambda i:i[1].shape[-1])
    batch = []
    for item in valid:
        n = item[1].shape[-1]
        if batch and (len(batch) >= max_batch or n*(len(batch)+1) > sample_budget or
                      n > 2*batch[0][1].shape[-1]):
            yield batch; batch = []
        batch.append(item)
    if batch:yield batch


def prepare_rows(rows, family, extractor):
    def prepare(row):
        try:
            wave, duration = load_waveform(row['audio_path'], family, extractor)
            return row, wave, duration, None
        except Exception as exc:
            return row, None, None, f'{type(exc).__name__}: {exc}'.replace('\n',' ').replace('\r',' ')
    with ThreadPoolExecutor(max_workers=4) as pool:
        source=iter(rows); pending=deque()
        for row in itertools.islice(source, 8):pending.append(pool.submit(prepare,row))
        while pending:
            result=pending.popleft().result()
            row=next(source,None)
            if row is not None:pending.append(pool.submit(prepare,row))
            yield result


def score_batch(model, batch, family, device):
    import torch
    # Retrying a smaller GPU batch preserves full inputs. Never turn a slow
    # recording into hours of invisible CPU inference.
    failed = False
    try:
        logits, probs = infer_batch(model,[item[1] for item in batch],family,device)
    except torch.cuda.OutOfMemoryError:
        failed = True
    if failed:
        torch.cuda.empty_cache()
        if len(batch) == 1:
            raise RuntimeError(f'Full-recording GPU OOM: {batch[0][0]["audio_path"]}; no audio was cropped or skipped')
        middle=len(batch)//2
        return (score_batch(model,batch[:middle],family,device) +
                score_batch(model,batch[middle:],family,device))
    return [(item[0]['row_index'],logit.tolist(),prob.tolist())
            for item,logit,prob in zip(batch,logits,probs)]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--job',type=int,required=True)
    p.add_argument('--rank',type=int,default=0)
    p.add_argument('--world',type=int,default=6)
    args=p.parse_args()
    import pandas as pd
    import torch
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    job=JOBS[args.job-1]; output=STATE/f'{args.job:02d}'
    manifest=json.loads((STATE/'manifest.json').read_text()); signature=manifest['sha256']
    execution=json.loads((STATE/'execution_fast.json').read_text())
    if execution['base_manifest_sha256'] != signature:
        raise ValueError('Fast execution belongs to a different input manifest')
    for path,digest in execution['source_sha256'].items():
        if file_hash(ROOT/path) != digest:raise ValueError(f'Fast source changed: {path}')
    benchmark=json.loads((STATE/f'fast_benchmark_{args.job:02d}.json').read_text())
    if (benchmark['status']!='passed' or benchmark['ops_sha256'] !=
            file_hash(ROOT/'evaluation/external_native_fast_ops.py') or
            benchmark['linear_sha256'] != file_hash(ROOT/'evaluation/external_native_fast_linear.py') or
            benchmark['linear_backend'] != 'tf32x3'):
        raise ValueError('Missing matching GPU parity verification')
    device='cuda:0'; model,metadata=load_model(job,device)
    if job['family']=='antideepfake':
        metadata['sdpa_layers']=enable_fast_attention(model)
    else:
        enable_df_batches(model)
        metadata['independent_convolutions']=preserve_convolution_rounding(model)
    from evaluation.external_native_fast_linear import install_fast_linear
    install_fast_linear()
    config=execution['jobs'][str(args.job)]
    max_batch=config['max_batch']; sample_budget=config['sample_budget']
    metadata.update(execution='fast_v1',base_signature=signature,rank=args.rank,world=args.world,
                    max_batch=max_batch,sample_budget=sample_budget,device_name=torch.cuda.get_device_name(),
                    matmul_allow_tf32=False,cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                    torch_version=torch.__version__)
    atomic_json(output/f'fast_load_rank{args.rank}.json',metadata)
    extractor=author_extractor(job) if job['family']=='df_arena' else None
    progress_path=output/f'progress_rank{args.rank}.json'
    started=time.monotonic(); processed=invalid=total=0
    for dataset in manifest['datasets']:
        subset=dataset['subset']; frame=pd.read_csv(dataset['annot_path'])
        directory=output/'parts'/subset; directory.mkdir(parents=True,exist_ok=True)
        part=directory/f'rank{args.rank}.csv'
        count=resume_count(part,frame,args.rank,args.world)
        expected=len(frame.iloc[args.rank::args.world]); total+=count
        done=directory/f'rank{args.rank}.completed.json'
        if done.exists():
            if json.loads(done.read_text()) != dict(signature=signature,rows=expected) or count!=expected:
                raise ValueError('Completed shard signature changed')
            continue
        def progress(**extra):
            atomic_json(progress_path,dict(state='running',execution='fast_v1',profile=job['profile'],
                subset=subset,subset_rows=count,subset_total=expected,processed_this_launch=processed,
                processed_including_resume=total,invalid_this_launch=invalid,
                elapsed_seconds=time.monotonic()-started,updated_at=timestamp(),**extra))
        rows=[dict(row_index=int(index),audio_path=row.audio_path,label=label(row.label))
              for index,row in frame.iloc[args.rank+args.world*count::args.world].iterrows()]
        source=iter(prepare_rows(rows,job['family'],extractor))
        with part.open('a',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=FIELDS)
            if part.stat().st_size==0:writer.writeheader()
            progress(phase='loading_audio')
            while True:
                items=list(itertools.islice(source,64))
                if not items:break
                scores={}
                for batch in batches(items,max_batch,sample_budget):
                    progress(phase='inference',active_batch=len(batch),
                             active_audio=batch[0][0]['audio_path'],
                             longest_audio_seconds=max(item[2] for item in batch))
                    for index,logits,probs in score_batch(model,batch,job['family'],device):
                        scores[index]=(logits,probs)
                for row,wave,duration,error in items:
                    record=dict(**row,status='invalid_audio' if error else 'ok',error=error or '',
                                duration_seconds=duration,device='cuda')
                    if error:invalid+=1
                    else:
                        logits,probs=scores[row['row_index']]
                        record.update(logit_spoof=logits[0],logit_bonafide=logits[1],
                                      score_spoof=probs[0],score_bonafide=probs[1])
                    writer.writerow(record); count+=1; processed+=1; total+=1
                stream.flush(); progress(phase='loading_audio')
            stream.flush(); os.fsync(stream.fileno())
        if count!=expected:raise ValueError('Incomplete shard')
        atomic_json(done,dict(signature=signature,rows=expected))
    atomic_json(output/f'worker_rank{args.rank}.completed.json',dict(signature=signature,updated_at=timestamp()))


if __name__=='__main__':main()
