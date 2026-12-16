"""Evaluate an architecture experiment's best checkpoint on every prepared test CSV."""
import csv
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from accelerate import Accelerator
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from evaluation.dataset import load_eval_datasets
from utils import produce_evaluation_file, calculate_minDCF_EER_CLLR


def subset_metrics(rows, groups, scores, labels, indices):
    if len(indices) != len(rows) or set(indices) != set(range(len(rows))):
        raise RuntimeError('Evaluation did not score every unique test sample exactly once')
    by_index = {idx: (score, label) for idx, score, label in zip(indices, scores, labels)}
    results = []
    for name, members in groups.items():
        group_scores, group_labels = zip(*(by_index[idx] for idx in members))
        result = {'subset': name, 'samples': len(members),
                  'bonafide': sum(group_labels), 'spoof': len(members) - sum(group_labels),
                  'eer_percent': None, 'min_dcf': None, 'cllr': None,
                  'status': 'single_class'}
        if len(set(group_labels)) == 2:
            dcf, eer, cllr = calculate_minDCF_EER_CLLR(group_scores, group_labels)
            result.update(eer_percent=float(eer), min_dcf=float(dcf), cllr=float(cllr), status='ok')
        results.append(result)
    return results


def main():
    checkpoint = Path(os.environ['MODEL_PATH']).resolve()
    test_dir = Path(os.environ['ARCH_TEST_DIR']).resolve()
    output = Path(os.environ['ARCH_EVAL_OUTPUT']).resolve()
    cfg = OmegaConf.load(checkpoint.parent.parent / '.hydra/config.yaml')
    # Reuse the existing evaluator's dataset and preparation configuration verbatim.
    eval_settings = OmegaConf.load(ROOT / 'configs/evaluation/evaluation.yaml')
    for key in ('batch_size', 'num_workers', 'split_batch'):
        cfg.evaluation[key] = eval_settings[key]
    cfg.evaluation.data = OmegaConf.load(ROOT / 'configs/evaluation/data/data.yaml')
    cfg.evaluation.data.datasets = {
        p.relative_to(test_dir).with_suffix('').as_posix(): {'annot_path': str(p)}
        for p in sorted(test_dir.rglob('*.csv')) if p != test_dir / 'bonafide.csv'
    }
    data_cfg = OmegaConf.to_container(cfg.evaluation.data, resolve=True)
    sliced = data_cfg['window_slicing'] or data_cfg['use_tta']
    if sliced and cfg.evaluation.batch_size > 1:
        raise ValueError('Original evaluation protocol requires batch_size=1 with slicing/TTA')
    accelerator = Accelerator(split_batches=cfg.evaluation.split_batch)
    datasets, path_mappings = load_eval_datasets(data_cfg)
    model = instantiate(cfg.model)
    if cfg.train.get('compile_model', False):
        model = torch.compile(model)
    model = accelerator.prepare(model)
    print(f'Loading MODEL_PATH={checkpoint}', flush=True)
    accelerator.load_state(str(checkpoint), load_kwargs={'weights_only': False})
    results = []
    output.mkdir(parents=True, exist_ok=True)
    for name, dataset in datasets.items():
        loader = accelerator.prepare(DataLoader(dataset,
            batch_size=cfg.evaluation.batch_size, num_workers=cfg.evaluation.num_workers))
        print(f'Evaluating {name}: {len(dataset)} samples', flush=True)
        scores, labels, paths, spoof_scores = produce_evaluation_file(
            loader, model, accelerator, sliced, return_details=True,
            path_mapping=path_mappings[name], strict=True)
        if accelerator.is_main_process:
            if len(scores) != len(dataset) or len(paths) != len(scores):
                raise RuntimeError(f'{name}: incomplete evaluation')
            metrics = subset_metrics(list(zip(paths, labels)), {name: list(range(len(labels)))},
                                     scores, labels, list(range(len(labels))))[0]
            results.append(metrics)
            score_path = output / 'scores' / (name + '.csv')
            score_path.parent.mkdir(parents=True, exist_ok=True)
            with score_path.open('w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['audio_path', 'score_spoof', 'score_bonafide', 'label'])
                writer.writerows(zip(paths, spoof_scores, scores, labels))
            with (output / 'metrics.csv').open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(results[0]))
                writer.writeheader()
                writer.writerows(results)
            print(json.dumps(metrics), flush=True)
        accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        payload = {'checkpoint': str(checkpoint), 'test_directory': str(test_dir),
                   'protocol': 'existing evaluation.dataset.EvalDataset, per subset',
                   'evaluation_config': OmegaConf.to_container(cfg.evaluation, resolve=True),
                   'metrics': results}
        temporary = output / 'results.json.tmp'
        temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
        temporary.replace(output / 'results.json')
    accelerator.wait_for_everyone()
    accelerator.end_training()


if __name__ == '__main__':
    main()
