#!/usr/bin/env python3
"""Fetch only the pinned safetensors/config/card files for requested models."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import fcntl
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'model-experiments/separate_test_queues_20261129'
CACHE = ROOT / 'local/checkpoints/huggingface_antideepfake/hub'
MODELS = [
    {'model_id': 'SpeechAntiSpoofingBenchmarks/XLS-R-2B-AntiDeepfake-NDA',
     'revision': 'f1dfe163036b428c7d148b7f3f00950a7e8b9ca0', 'size': '2b'},
    {'model_id': 'SpeechAntiSpoofingBenchmarks/XLS-R-1B-AntiDeepfake',
     'revision': '33e3d04735512706b0b6495c31253cf797c29bed', 'size': '1b'},
]


def write(value):
    STATE.mkdir(parents=True, exist_ok=True)
    value['updated_at'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    p = STATE / 'antideepfake_download.json'
    t = p.with_suffix('.tmp'); t.write_text(json.dumps(value, indent=2) + '\n'); t.replace(p)


def main():
    STATE.mkdir(parents=True, exist_ok=True)
    lock = (STATE / '.download.lock').open('w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print('A download worker is already active', flush=True)
        return
    # conda activation on this server replaces working proxy settings with an
    # unavailable localhost SOCKS proxy; retain the launcher's private profile.
    profile = STATE / 'network.env'
    if profile.exists():
        result = subprocess.run(['bash', '-c', 'source "$1"; env -0', 'bash', str(profile)],
                                capture_output=True, check=True)
        for key in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'NO_PROXY',
                    'http_proxy', 'https_proxy', 'all_proxy', 'no_proxy'):
            os.environ.pop(key, None)
        os.environ.update(dict(item.decode().split('=', 1) for item in result.stdout.split(b'\0') if item))
    os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '120'
    os.environ['HF_HUB_DISABLE_XET'] = '1'
    from huggingface_hub import HfApi, hf_hub_download
    sys.path.insert(0, str(ROOT))
    from scripts.http_checkpoint_download import download_blob
    ready = []
    for model in MODELS:
        info = HfApi().model_info(model['model_id'], revision=model['revision'], files_metadata=True)
        source = next(f for f in info.siblings if f.rfilename == 'model.safetensors')
        write({'state': 'downloading', 'current': model, 'bytes': source.size, 'ready': ready})
        snapshot = None
        for filename in ('config.json', 'README.md'):
            path = hf_hub_download(model['model_id'], filename, revision=model['revision'], cache_dir=str(CACHE))
            snapshot = str(Path(path).parent)
        expected = source.lfs.sha256
        blob = CACHE / ('models--' + model['model_id'].replace('/', '--')) / 'blobs' / expected
        def progress(**values):
            write({'state': 'downloading', 'current': model, 'bytes': source.size, 'ready': ready,
                   'network_route': 'direct_cdn', **values})
        download_blob(f"https://huggingface.co/{model['model_id']}/resolve/{model['revision']}/model.safetensors",
                      blob, source.size, expected, progress, use_environment_proxy=False)
        link = Path(snapshot) / 'model.safetensors'
        temporary = link.with_name('.model.safetensors.link.tmp')
        if temporary.is_symlink():temporary.unlink()
        temporary.symlink_to(os.path.relpath(blob, link.parent)); temporary.replace(link)
        ready.append({**model, 'snapshot': snapshot, 'weights_sha256': expected, 'weights_bytes': source.size})
        write({'state': 'downloading', 'ready': ready})
    write({'state': 'complete', 'ready': ready})


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        write({'state': 'failed', 'error': str(exc)})
        raise
