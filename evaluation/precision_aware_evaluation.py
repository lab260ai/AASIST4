"""Run the original evaluator with the checkpoint's explicit BN/FSDP policy.

The original EvalDataset, load_audio, preprocessing, cropping, distributed score
gathering and CSV export are used unchanged. Only model numerical precision and
undefined single-class metric handling are adapted.
"""
from contextlib import ExitStack
import importlib.util
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'evaluation'))

import hydra
from omegaconf import OmegaConf
from single_class_evaluation import metrics_with_optional_eer
from utils.fsdp_precision import configure_fsdp_buffer_precision, prepare_fp32_batch_norm


def run_original(cfg, original):
    if cfg.evaluation.get('seed') is not None:
        from accelerate.utils import set_seed
        set_seed(int(cfg.evaluation.seed))
    requested = cfg.train.get('fsdp_buffer_dtype')
    if requested not in (None, 'float32'):
        raise ValueError(f'Unsupported checkpoint buffer precision: {requested}')
    record = {'requested_buffer_dtype': requested, 'checkpoint': os.getenv('MODEL_PATH'),
              'original_evaluator': str(ROOT / 'evaluation/evaluation.py')}
    accelerator_factory = original.Accelerator
    instantiate = original.instantiate
    main_process = True

    def accelerator_with_precision(*args, **kwargs):
        nonlocal main_process
        accelerator = accelerator_factory(*args, **kwargs)
        main_process = getattr(accelerator, 'is_main_process', True)
        record['fsdp_policy'] = configure_fsdp_buffer_precision(accelerator, requested)
        return accelerator

    def instantiate_with_precision(*args, **kwargs):
        model = instantiate(*args, **kwargs)
        if requested == 'float32':
            record['fp32_batchnorm_modules'] = prepare_fp32_batch_norm(model)
        model_path = os.getenv('MODEL_PATH')
        if model_path and main_process:
            destination = Path(model_path).parent.parent / 'evaluation_precision.json'
            destination.write_text(json.dumps(record, indent=2) + '\n')
        print('Evaluation numerical protocol: ' + json.dumps(record), flush=True)
        return model

    with ExitStack() as stack:
        stack.enter_context(patch.object(original, 'calculate_minDCF_EER_CLLR', metrics_with_optional_eer))
        if requested == 'float32':
            stack.enter_context(patch.object(original, 'Accelerator', accelerator_with_precision))
            stack.enter_context(patch.object(original, 'instantiate', instantiate_with_precision))
        return original.main.__wrapped__(cfg)


@hydra.main(config_path=os.getenv('CONFIG_PATH'), config_name='config', version_base='1.1')
def main(cfg):
    import mlop
    mlop.Settings.mode = 'noop'
    spec = importlib.util.spec_from_file_location('aasist_original_evaluator', ROOT / 'evaluation/evaluation.py')
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    run_original(cfg, original)


if __name__ == '__main__':
    main()
