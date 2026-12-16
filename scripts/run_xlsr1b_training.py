#!/usr/bin/env python3
"""Prefetch XLS-R, optionally wait for another run, then use train/train.sh."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
STATE=ROOT/'model-experiments/xlsr1b_20261010'
RUN_NAME='w2v2x1b_2mlp_mlp_aasist_original_data'
MODEL='w2v2x1b_2mlp_mlp_aasist'
RESUME=None
PATIENCE=50000
MODEL_ID='facebook/wav2vec2-xls-r-1b'
HIDDEN_SIZE=1280
MAX_EPOCHS=10
CACHE=ROOT/'local/checkpoints/huggingface_xlsr1b/hub'
WAIT_FOR=None

def status(state,**values):
    payload={'state':state,'run_name':RUN_NAME,'updated_at':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'resume_checkpoint':str(RESUME) if RESUME else None,**values}
    temp=STATE/'status.json.tmp'
    temp.write_text(json.dumps(payload,indent=2)+'\n');temp.replace(STATE/'status.json')
    print(json.dumps(payload),flush=True)

def main():
    os.chdir(ROOT);STATE.mkdir(parents=True,exist_ok=True)
    lock=(STATE/'.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if Path(os.environ.get('CONDA_PREFIX','')).name!='antispoof3':raise RuntimeError('Activate conda antispoof3')
    if (STATE/'completed.json').exists():
        print('Training already completed.');return
    resume_step=0
    if RESUME:
        import sys
        sys.path.insert(0,str(ROOT))
        from utils.checkpoint_utils import read_resume_progress
        resume_step,_=read_resume_progress(RESUME)
        required=['pytorch_model_fsdp.bin','pytorch_model_fsdp_1.bin','optimizer.bin','scheduler.bin',
                  *[f'random_states_{rank}.pkl' for rank in range(6)]]
        for name in required:
            if not (RESUME/name).is_file():raise FileNotFoundError(RESUME/name)
    # Private env is prepared before tmux; this also refreshes stale proxy values.
    envfile=STATE/'train.env'
    result=subprocess.run(['bash','-c','set -a; source "$1"; python -c "import os,json; print(json.dumps(dict(os.environ)))"','bash',str(envfile)],capture_output=True,text=True,check=True)
    env=json.loads(result.stdout)
    os.environ.update(env)
    from huggingface_hub import snapshot_download
    status('downloading_model',model_id=MODEL_ID)
    snapshot=snapshot_download(MODEL_ID,cache_dir=str(CACHE),allow_patterns=['config.json','preprocessor_config.json','pytorch_model.bin'],local_files_only=bool(RESUME))
    info=json.loads((Path(snapshot)/'config.json').read_text())
    assert info['hidden_size']==HIDDEN_SIZE and info['num_hidden_layers']==48
    settings={'model_config':MODEL,'model_id':MODEL_ID,'model_revision':Path(snapshot).name,
              'training_data':'original 52 configured datasets','validation_data':'original 9 configured datasets',
              'max_epochs':MAX_EPOCHS,'validation_interval':25000,'early_stopping_patience_steps':PATIENCE,
              'wait_for_state_directory':str(WAIT_FOR) if WAIT_FOR else None,
              'resume_checkpoint':str(RESUME) if RESUME else None,'resume_step':resume_step,
              'train_batch_size':int(env['TRAIN_BATCH_SIZE']),'validation_batch_size':int(env['VAL_BATCH_SIZE']),
              'gradient_accumulation_steps':int(env['GRADIENT_ACCUMULATION_STEPS']),
              'augmentation_profile':'existing default augmentations','checkpoint_policy':'best pooled validation EER only'}
    (STATE/'settings.json').write_text(json.dumps(settings,indent=2)+'\n')
    if WAIT_FOR:
        while True:
            previous=json.loads((WAIT_FOR/'status.json').read_text())
            if previous['state'] in ('failed','blocked'):
                raise RuntimeError(f'Preceding run {WAIT_FOR} failed; refusing automatic launch')
            completed=((WAIT_FOR/'completed.json').exists() and previous['state']=='complete')
            completed=completed or ((WAIT_FOR/'stopped.json').exists() and previous['state']=='stopped')
            memory=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],
                                  capture_output=True,text=True,check=True)
            gpu_memory=[int(line) for line in memory.stdout.splitlines() if line.strip()]
            if completed and len(gpu_memory)==6 and max(gpu_memory)<1024:break
            status('waiting_for_previous_run',wait_for=str(WAIT_FOR),previous_state=previous['state'],
                   gpu_memory_used_mib=gpu_memory,model_config=MODEL,max_epochs=MAX_EPOCHS)
            time.sleep(30)
    # The shell sources this file again; keep all ranks offline after prefetch.
    from run_augmentation_experiments import write_env
    write_env(envfile,envfile,{'HF_HUB_OFFLINE':1,'TRANSFORMERS_OFFLINE':1})
    if WAIT_FOR:
        write_env(ROOT/'.env',ROOT/'.env',{'WANDB_RUN_NAME':RUN_NAME,'MLOP_RUN':RUN_NAME,
                                         'MAX_EPOCHS':MAX_EPOCHS,'EARLY_STOPPING_PATIENCE_STEPS':'' if PATIENCE is None else PATIENCE})
    args=['./train/train.sh',f'model={MODEL}','data.train_config.train_single_csv=null',
          'data.dev_config.val_csv_dir=null','data.train_config.train_data_percent=100',
          'train.keep_best_only=true',f'train.early_stopping_patience_steps={PATIENCE if PATIENCE is not None else "null"}',
          f'continue_from_checkpoint={RESUME if RESUME else "null"}',
          f'train.max_epochs={MAX_EPOCHS}','val.training_steps_to_eval=25000']
    env['ENV_FILE_PATH']=str(envfile)
    env['HF_HUB_OFFLINE']='1'
    env['TRANSFORMERS_OFFLINE']='1'
    status('running',model_config=MODEL,log=str(STATE/'training.log'))
    existing_outputs=set((ROOT/'outputs'/RUN_NAME).glob('run_*'))
    with (STATE/'training.log').open('a') as log:
        process=subprocess.Popen(args,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        while process.poll() is None:
            outputs=sorted(set((ROOT/'outputs'/RUN_NAME).glob('run_*'))-existing_outputs)
            values={'pid':process.pid,'model_config':MODEL,'log':str(STATE/'training.log')}
            if outputs:
                values['output_directory']=str(outputs[-1])
                best=outputs[-1]/'checkpoints/best.json'
                if best.exists():values['best']=json.loads(best.read_text())
            status('running',**values)
            time.sleep(30)
        if process.returncode:raise RuntimeError(f'Training exited with code {process.returncode}; see training.log')
    (STATE/'completed.json').write_text(json.dumps({'run_name':RUN_NAME,'completed_at':time.time()},indent=2)+'\n')
    status('complete')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state-dir',type=Path,default=STATE)
    parser.add_argument('--resume-checkpoint',type=Path)
    parser.add_argument('--disable-early-stopping',action='store_true')
    parser.add_argument('--model-size',choices=('1b','2b'),default='1b')
    parser.add_argument('--max-epochs',type=int,default=10)
    parser.add_argument('--wait-for-state-dir',type=Path)
    options=parser.parse_args()
    STATE=options.state_dir.resolve()
    RESUME=options.resume_checkpoint.resolve() if options.resume_checkpoint else None
    if options.max_epochs<1:parser.error('--max-epochs must be positive')
    MAX_EPOCHS=options.max_epochs
    WAIT_FOR=options.wait_for_state_dir.resolve() if options.wait_for_state_dir else None
    if options.model_size=='2b':
        MODEL='w2v2x2b_2mlp_mlp_aasist'
        RUN_NAME='w2v2x2b_2mlp_mlp_aasist_original_data_5epochs'
        MODEL_ID='facebook/wav2vec2-xls-r-2b'
        HIDDEN_SIZE=1920
        CACHE=ROOT/'local/checkpoints/huggingface_xlsr2b/hub'
    if options.disable_early_stopping:PATIENCE=None
    try:main()
    except BaseException as exc:
        if STATE.exists():status('failed',error=str(exc))
        raise
