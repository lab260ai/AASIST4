#!/usr/bin/env python3
"""Download only pinned sources/configs/weights; verify all weight SHA256s."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.external_native_common import (JOBS, STATE, AUTHOR_ROOT, AUTHOR_REVISION,
    FAIRSEQ_ROOT, FAIRSEQ_REVISION, atomic_json, timestamp, weights_path, source_dir, ssl_config)
from scripts.http_checkpoint_download import download_blob


def main():
    import requests
    STATE.mkdir(parents=True, exist_ok=True)
    lock = (STATE / '.prefetch.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for directory, revision in [(AUTHOR_ROOT, AUTHOR_REVISION), (FAIRSEQ_ROOT, FAIRSEQ_REVISION)]:
        actual = subprocess.check_output(['git', '-C', str(directory), 'rev-parse', 'HEAD'], text=True).strip()
        if actual != revision:raise ValueError(f'Author source revision changed: {directory.name}')
    session = requests.Session(); session.trust_env = False
    ready = []
    for job in JOBS:
        def write(**values):
            atomic_json(STATE / 'weights_status.json', dict(state='preparing', current=job['profile'],
                        ready=ready, updated_at=timestamp(), **values))
        write()
        if job['family'] == 'df_arena':
            definitions = [(job['source_repo'], job['source_revision'], source_dir(job),
                            ['backbone.py', 'conformer.py', 'feature_extraction_antispoofing.py',
                             'configuration_antispoofing.py', 'modeling_antispoofing.py', 'pipeline_antispoofing.py', 'config.json']),
                           (job['ssl_repo'], job['ssl_revision'], ssl_config(job).parent, ['config.json'])]
            for repo, revision, directory, names in definitions:
                directory.mkdir(parents=True, exist_ok=True)
                for name in names:
                    # Fetch pinned text files even if a previous inspection cached them.
                    response = session.get(f'https://huggingface.co/{repo}/resolve/{revision}/{name}', timeout=(15, 60))
                    response.raise_for_status(); (directory / name).write_bytes(response.content)
                atomic_json(directory / 'metadata.json', dict(repo=repo, revision=revision))
        download_blob(f"https://huggingface.co/{job['repo']}/resolve/{job['revision']}/{job['filename']}",
                      weights_path(job), job['size'], job['sha256'], write, use_environment_proxy=False)
        ready.append(dict(profile=job['profile'], path=str(weights_path(job)), sha256=job['sha256']))
        write(phase='verified')
    atomic_json(STATE / 'weights_status.json', dict(state='complete', ready=ready, updated_at=timestamp()))


if __name__ == '__main__':
    try:main()
    except Exception as exc:
        atomic_json(STATE / 'weights_status.json', dict(state='failed', error=str(exc), updated_at=timestamp()))
        raise
