"""Pinned inputs for the four external systems, each using its own protocol."""
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / 'model-experiments/external_native_evaluation_20261201'
AUTHOR_ROOT = ROOT / 'local/vendor/AntiDeepfake-native'
AUTHOR_REVISION = '86098091c52c5d0e38c44396c95608f93b0f648d'
FAIRSEQ_ROOT = ROOT / 'local/vendor/fairseq-antideepfake'
FAIRSEQ_REVISION = '862efab86f649c04ea31545ce28d13c59560113d'
OLD = ROOT / 'model-experiments/antideepfake_test_evaluation_20261129'

JOBS = [
    dict(number=1, profile='antideepfake_2b_nda', family='antideepfake', backbone='xlsr_2b',
         repo='SpeechAntiSpoofingBenchmarks/XLS-R-2B-AntiDeepfake-NDA',
         revision='f1dfe163036b428c7d148b7f3f00950a7e8b9ca0', filename='model.safetensors',
         size=8651845440, sha256='ce3d3fe3d1c9a02bd0bad54b2ced163b17c93eae741910d3064cce6ec08f6f86'),
    dict(number=2, profile='antideepfake_1b', family='antideepfake', backbone='xlsr_1b',
         repo='SpeechAntiSpoofingBenchmarks/XLS-R-1B-AntiDeepfake',
         revision='33e3d04735512706b0b6495c31253cf797c29bed', filename='model.safetensors',
         size=3862169656, sha256='57da6a47234bb8aad0c61b7f575378a12c2734a30f1f395b95bbf97ed4ba5373'),
    dict(number=3, profile='df_arena_1b', family='df_arena', backbone='DF_Arena_1B',
         repo='SpeechAntiSpoofingBenchmarks/DF_Arena_1B_V_1',
         revision='46391e250e4c3340f521606bd8958f9645e68abb', filename='pytorch_model.bin',
         size=4591794734, sha256='780bc14fd4c15e65d58efdef728427cf03cd29cd60be528e97badf8c89087988',
         source_repo='Speech-Arena-2025/DF_Arena_1B_V_1',
         source_revision='fb6ce85de12c2c5a509d89114adaf827dd75f49f',
         ssl_repo='facebook/wav2vec2-xls-r-1b', ssl_revision='35eaea9a0ed0f97592277d79208e40ab8917d1e3'),
    dict(number=4, profile='df_arena_500m', family='df_arena', backbone='DF_Arena_500M',
         repo='SpeechAntiSpoofingBenchmarks/DF_Arena_500M_V_1',
         revision='70b62b76b2e09af16c11b48b37f6c8b8408e7c7d', filename='pytorch_model.bin',
         size=1745031842, sha256='ebd7662047f3b33a6a0fcb9d205bbdcea07220bf42853ae57c6cf4d8e40f66a2',
         source_repo='Speech-Arena-2025/DF_Arena_500M_V_1',
         source_revision='8258fa8e74ff9b8ad20d4c939c1a7f694a6e4080',
         ssl_repo='facebook/wav2vec2-xls-r-300m', ssl_revision='1a640f32ac3e39899438a2931f9924c02f080a54'),
]


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def timestamp():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def label(value):
    text = str(value).strip().lower()
    if text in ('1', '1.0', 'real', 'bonafide', 'bona-fide', 'bona_fide'):return 1
    if text in ('0', '0.0', 'fake', 'spoof'):return 0
    raise ValueError(f'Unknown audio label: {value!r}')


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(16 * 1024**2), b''):digest.update(chunk)
    return digest.hexdigest()


def weights_path(job):
    if job['family'] == 'antideepfake':
        return (ROOT / 'local/checkpoints/huggingface_antideepfake/hub' /
                ('models--' + job['repo'].replace('/', '--')) / 'blobs' / job['sha256'])
    return ROOT / 'local/checkpoints/external_native' / job['profile'] / job['filename']


def source_dir(job):
    return STATE / 'sources' / job['source_repo'].replace('/', '--')


def ssl_config(job):
    return STATE / 'sources' / job['ssl_repo'].replace('/', '--') / 'config.json'


def protocol(job):
    return dict(
        precision='float32', batch_size=1, autocast=False, fsdp=False,
        classes={'0': 'spoof', '1': 'bonafide'}, eer_score='softmax(logits)[1]',
        audio=(dict(loader='torchaudio.load', mono='mean channels', sample_rate=16000,
                    resample='torchaudio.functional.resample', normalization='full-waveform LayerNorm',
                    window='full utterance', preemphasis=False, padding=False)
               if job['family'] == 'antideepfake' else
               dict(loader='librosa.load(sr=16000), as in model-card usage', mono=True,
                    normalization='none', window='first 64600 samples',
                    padding='author feature extractor tile-repeat', preemphasis=False)),
        invalid_audio='Explicit row with null scores and error; never replaced by silence',
        oom_policy='Retry the same full waveform in FP32 on CPU; never truncate',
    )
