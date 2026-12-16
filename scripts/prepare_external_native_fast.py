#!/usr/bin/env python3
"""Record an explicit, audited execution change without rewriting input lineage."""
import fcntl
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.external_native_common import STATE,JOBS,atomic_json,timestamp,file_hash
from scripts.run_external_native_evaluation import make_manifest
from evaluation.external_native import resume_count


def main():
    import pandas as pd
    lock=(STATE/'.queue.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=make_manifest()
    sources=['evaluation/external_native_fast.py','evaluation/external_native_fast_ops.py',
             'evaluation/external_native_fast_linear.py','scripts/run_external_native_evaluation.py',
             'scripts/benchmark_external_native_fast.py']
    hashes={p:file_hash(ROOT/p) for p in sources}
    evidence={}
    for number in [2,3,4]:
        path=STATE/f'fast_benchmark_{number:02d}.json'
        b=json.loads(path.read_text())
        assert b['status']=='passed' and b['samples']>=100
        assert b['ops_sha256']==hashes['evaluation/external_native_fast_ops.py']
        assert b['linear_sha256']==hashes['evaluation/external_native_fast_linear.py']
        assert b['linear_backend']=='tf32x3'
        assert b['mixed_max_probability_abs_error']<1e-4
        evidence[str(number)]=dict(path=str(path),sha256=file_hash(path),samples=b['samples'],
            max_probability_abs_error=max(b['mixed_max_probability_abs_error'],b['max_probability_abs_error']))
    existing=STATE/'execution_fast.json'
    if existing.exists():
        previous=json.loads(existing.read_text())
        if previous['source_sha256']!=hashes:raise ValueError('Existing fast execution differs; explicit new migration required')
        print('Matching fast execution already prepared');return
    prefixes={}; frames={}
    for job in JOBS:
        output=STATE/f"{job['number']:02d}"
        if (output/'completed.json').exists():
            prefixes[str(job['number'])]=dict(already_complete=True,completion_sha256=file_hash(output/'completed.json'))
            continue
        parts={}
        for d in manifest['datasets']:
            for rank in range(6):
                path=output/'parts'/d['subset']/f'rank{rank}.csv'
                if not path.exists():continue
                if d['subset'] not in frames:frames[d['subset']]=pd.read_csv(d['annot_path'])
                n=resume_count(path,frames[d['subset']],rank,6)
                parts[str(path.relative_to(STATE))]=dict(rows=n,sha256=file_hash(path),bytes=path.stat().st_size,
                                                        next_row_index=rank+6*n)
        prefixes[str(job['number'])]=dict(parts=parts,retained_rows=sum(p['rows'] for p in parts.values()))
    payload=dict(version=1,created_at=timestamp(),base_manifest_sha256=manifest['sha256'],
        source_sha256=hashes,parity_evidence=evidence,resume_prefixes=prefixes,
        packages={name:importlib.metadata.version(name) for name in ['torch','triton']},
        input_protocol='Unchanged author waveform loading, normalization, durations and weights',
        arithmetic='FP32 tensors and accumulation; Triton tf32x3 linear decomposition; never plain TF32 matmul or BF16',
        attention='AntiDeepfake SDPA without unused returned matrices; independent convolution + masked transformer batching',
        df_arena='Author forward with batch-axis pre-hook; batch-1 convolution kernels preserved',
        pooling='AntiDeepfake: original adaptive average pooling over valid frames only',
        failure_policy='GPU batch halves on OOM. Single-record GPU OOM stops explicitly; no silent CPU/crop/skip',
        jobs={str(n):dict(max_batch=16,sample_budget=16*64600) for n in [2,3,4]})
    payload['sha256']=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    atomic_json(existing,payload)
    print(json.dumps(dict(state='prepared',sha256=payload['sha256'],retained_rows={k:v.get('retained_rows','complete') for k,v in prefixes.items()},parity=evidence),indent=2))


if __name__=='__main__':main()
