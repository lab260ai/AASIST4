#!/usr/bin/env python3
"""Two fresh SSL+backend training runs on the unchanged default train/val data."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_augmentation_experiments import write_env
STATE=ROOT/'model-experiments/xlsr_backends_20261204'
SSL_REVISION='1a640f32ac3e39899438a2931f9924c02f080a54'
SSL_PATH=Path('/data/home/maslov/.cache/huggingface/hub/models--facebook--wav2vec2-xls-r-300m/snapshots')/SSL_REVISION
JOBS=[dict(number=i+1,config=f'xlsr300m_{name}',seed=42,run_name=f'xlsr300m_last_{name}_seed42_20261204')
      for i,name in enumerate(['nes2net','mamba'])]


def atomic_json(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def status(state,**values):
    values.update(state=state,updated_at=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    atomic_json(STATE/'status.json',values)
    print(json.dumps(values),flush=True)


def overrides(job):
    return [f"model={job['config']}",f"model.config.ssl_encoder.params.model_name_or_path={SSL_PATH}",
            f"train.seed={job['seed']}",'train.fsdp_buffer_dtype=float32','train.compile_model=false',
            'train.max_epochs=10','train.early_stopping_patience_steps=100000','val.training_steps_to_eval=25000',
            'train.keep_best_only=true','data.train_config.train_single_csv=null','data.dev_config.val_csv_dir=null',
            'data.train_config.train_data_percent=100','data.train_config.force_apply_codec=null',
            'data.train_config.force_apply_augs=null','continue_from_checkpoint=null']


def main():
    os.chdir(ROOT);STATE.mkdir(parents=True,exist_ok=True)
    lock=(STATE/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if Path(os.environ.get('CONDA_PREFIX','')).name!='antispoof3':raise RuntimeError('Activate antispoof3')
    if not (SSL_PATH/'pytorch_model.bin').is_file():raise FileNotFoundError('Original XLS-R pretrain missing')
    source=STATE/'source.env'
    result=subprocess.run(['bash','-c','set -a; source "$1"; env -0','bash',str(source)],capture_output=True,check=True)
    os.environ.update(dict(item.decode().split('=',1) for item in result.stdout.split(b'\0') if item))
    atomic_json(STATE/'experiments.json',JOBS)
    for job in JOBS:
        smoke=json.loads((STATE/f"smoke_{job['config']}.json").read_text())
        if smoke['status']!='passed' or smoke['world_size']!=6 or smoke['batch_size_per_gpu']!=32:
            raise ValueError('Matching six-GPU smoke check missing')
        backend='models/nes2net.py' if job['number']==1 else 'models/xlsr_mamba.py'
        for filename in [backend,f"configs/model/{job['config']}.yaml"]:
            if smoke['source_sha256'][filename]!=hashlib.sha256((ROOT/filename).read_bytes()).hexdigest():
                raise ValueError(f'Validated backend changed: {filename}')
    files=['models/nes2net.py','models/xlsr_mamba.py','models/ssl_encoders/w2v2.py',
           'configs/model/xlsr300m_nes2net.yaml','configs/model/xlsr300m_mamba.yaml',
           'train/train.py','train/trainer.py','utils/fsdp_precision.py','configs/data/data.yaml',
           'configs/augmentations/augmentations.yaml','scripts/run_xlsr_backend_experiments.py']
    protocol=dict(jobs=JOBS,ssl_model='facebook/wav2vec2-xls-r-300m',ssl_revision=SSL_REVISION,
        initialization='Original pretrained SSL; random independent backends; no anti-spoofing checkpoint loaded',
        ssl_features='Last hidden layer only, no weighted SSL aggregation',training='Full SSL and full backend',
        data='Unchanged full default train/val, original per-dataset augmentation flags',
        max_epochs=10,early_stopping_patience_steps=100000,validation_interval_steps=25000,
        batch_size_per_gpu=32,world_size=6,effective_batch_size=192,gradient_accumulation=1,lr=1e-5,
        compile_model=False,ssl_gradient_checkpointing=True,fsdp_parameters='bfloat16',fsdp_buffers='float32',
        checkpoints='One best validation EER checkpoint per experiment',
        nes2net='Original nested scales 8x8, SE ratio 1, dilation 1, mean pool; 2-logit CE classifier',
        mamba='Dual-column Mamba-v1: width144, 6 blocks/direction, state16, conv4, expand2; native initialization',
        mamba_training_correction='Final norm includes each direction last mixer output; avoids dead final mixers in upstream fused path',
        data_verification_sha256=hashlib.sha256((STATE/'data_verification.json').read_bytes()).hexdigest(),
        dependencies=json.loads((STATE/'dependencies.json').read_text()),
        source_revisions={name:json.loads((ROOT/'local/vendor/xlsr-backends-20261204'/name/'source.json').read_text()) for name in ['nes2net','xlsr_mamba','hf_mamba']},
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files})
    protocol_path=STATE/'protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text())!=protocol:raise ValueError('Training protocol changed')
    atomic_json(protocol_path,protocol)
    process=None
    try:
        for job in JOBS:
            complete=STATE/f"{job['number']:02d}.completed.json"
            if complete.exists():
                if json.loads(complete.read_text())['job']!=job:raise ValueError('Completed experiment changed')
                continue
            updates={'PROJECT_ROOT':ROOT,'CONFIG_PATH':ROOT/'configs','TRAIN_SCRIPT_PATH':ROOT/'train/train.py',
                'ACCELERATE_CONFIG_PATH':ROOT/'configs/accelerate_config.yaml',
                'WANDB_RUN_NAME':job['run_name'],'MLOP_RUN':job['run_name'],
                'MAX_EPOCHS':10,'TRAIN_STEPS_TO_EVAL':25000,'EARLY_STOPPING_PATIENCE_STEPS':100000,
                'TRAIN_SEED':42,'PYTHONHASHSEED':42,'TRAIN_BATCH_SIZE':32,'VAL_BATCH_SIZE':32,
                'GRADIENT_ACCUMULATION_STEPS':1,'EVAL_FIRST':'false','EVAL_AFTER_EPOCH':'false',
                'TRAIN_SINGLE_CSV':'','VAL_CSV_DIR':'','HF_HUB_OFFLINE':1,'TRANSFORMERS_OFFLINE':1,
                'PYTHONPATH':str(ROOT/'local/vendor/xlsr-backend-deps')+':'+str(ROOT)}
            envfile=STATE/f"{job['number']:02d}.env";write_env(source,envfile,updates);envfile.chmod(0o600)
            write_env(ROOT/'.env',ROOT/'.env',{k:updates[k] for k in
                ('WANDB_RUN_NAME','MLOP_RUN','MAX_EPOCHS','TRAIN_STEPS_TO_EVAL','EARLY_STOPPING_PATIENCE_STEPS')})
            env=os.environ.copy();env.update({k:str(v) for k,v in updates.items()});env['ENV_FILE_PATH']=str(envfile)
            output_parent=ROOT/'outputs'/job['run_name'];previous=list(output_parent.glob('run_*'))
            command=overrides(job)
            if len(previous)>1:raise ValueError('Multiple output directories; refusing ambiguous resume')
            if previous:
                output=previous[0];best_path=output/'checkpoints/best.json'
                if not best_path.exists():raise RuntimeError(f'Interrupted before first checkpoint: {output}; explicit restart required')
                best=json.loads(best_path.read_text());checkpoint=best_path.parent/best['checkpoint']
                for name in ['pytorch_model_fsdp.bin','optimizer.bin','scheduler.bin',*[f'random_states_{r}.pkl' for r in range(6)]]:
                    if not (checkpoint/name).is_file():raise FileNotFoundError(checkpoint/name)
                command=[v for v in command if not v.startswith('continue_from_checkpoint=')]+[f'continue_from_checkpoint={checkpoint}']
            else:output=output_parent/time.strftime('run_%Y-%m-%d_%H-%M-%S',time.gmtime())
            values=dict(experiment=job['number'],queue_length=2,run_name=job['run_name'],model=job['config'],
                        output_directory=str(output),log=str(STATE/f"{job['number']:02d}.log"),attempt_started_at=time.time())
            status('starting',**values)
            with Path(values['log']).open('a') as log:
                process=subprocess.Popen(['./train/train.sh',*command,f'hydra.run.dir={output}'],cwd=ROOT,env=env,
                                          stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                while process.poll() is None:
                    for filename,key in [('initialization.json','initialization'),('checkpoints/best.json','best')]:
                        p=output/filename
                        if p.exists():values[key]=json.loads(p.read_text())
                    status('running',pid=process.pid,**values);time.sleep(30)
                if process.returncode:raise RuntimeError(f"{job['run_name']} exited {process.returncode}; see {values['log']}")
            values['best']=json.loads((output/'checkpoints/best.json').read_text())
            atomic_json(complete,dict(job=job,completed_at=time.time(),**values));process=None
        status('complete',experiments=2)
    except BaseException as exc:
        if process and process.poll() is None:
            os.killpg(process.pid,signal.SIGTERM)
            try:process.wait(timeout=30)
            except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL)
        status('failed',error=str(exc));raise


if __name__=='__main__':main()
