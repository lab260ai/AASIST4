#!/usr/bin/env python3
"""
Compute overall EER across multiple datasets and models.

You specify, for each dataset, where JSON score files are stored and what
dataset-specific logic from `parse_json_single.py` should be used.

The script:
    - monkey-patches `evaluate_scores` and `evaluate_combined_scores`
      in `parse_json_single.py` to COLLECT labels/predictions instead of
      computing EER per-file;
    - calls the existing dataset-specific functions (compute_*);
    - aggregates labels/predictions per model across all datasets;
    - computes an overall EER for each model.

Edge case handling:
    - If for some model all labels are 0 or all 1, EER is undefined.
      In this case the script reports that and skips EER computation
      for this model.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
from tqdm import tqdm

import parse_json_single as pjs


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Each entry describes ONE dataset you want to include into the overall EER.
#
# Fields:
#   - name: just a human‑readable name for printing
#   - kind: "single" or "combined"
#       * "single"   -> use compute_* function that expects (files_list, dataset_root)
#       * "combined" -> use compute_combined(path0, path1)
#   - func: name of the function in parse_json_single to call
#   - scores_path: for "single" kind — directory with JSON score files
#   - dataset_root: for "single" kind — dataset root (or CSV path) as in parse_json_single
#   - path0, path1: for "combined" kind — same semantics as in parse_json_single.compute_combined
#
# TODO: fill this list with your real paths and functions.
DATASETS = [
    # ADD 2022 DEV
    {
        "name": "add22_dev",
        "kind": "single",
        "func": "compute_add22_dev",
        "scores_path": "/home/kirill/AASIST3.1/metadatas/add_2022_d/",
        "dataset_root": "/home/kirill/mnt/users_4tb/datasets/add2022/",
    },

    # ADD 2023 Track1.2 dev
    {
        "name": "add23_track12_dev",
        "kind": "single",
        "func": "compute_add23track12train_dev",
        "scores_path": "/home/kirill/AASIST3.1/metadatas/add_2022_d",
        "dataset_root": "/home/kirill/mnt/users_4tb/datasets/add23_track12_train_dev/",
    },

    # ASVspoof2019 LA dev
    {
        "name": "asvspoof2019_dev",
        "kind": "single",
        "func": "compute_asvspoof2019_dev",
        "scores_path": "/home/kirill/AASIST3.1/metadatas/HUB_asvspoof2019_D/",
        "dataset_root": "/home/kirill/mnt/users_4tb/datasets/asvspoof2019/",
    },

    # ASVspoof2021 DF
    {
        "name": "asvspoof2021_df",
        "kind": "single",
        "func": "compute_asvspoof2021_df",
        "scores_path": "/home/kirill/AASIST3.1/metadatas/HUB_asvspoof2021_DF/",
        "dataset_root": "/home/kirill/mnt/users_4tb/datasets/asvspoof2021_DF/",
    },

    # ASVspoof2021 LA
    {
        "name": "asvspoof2021_la",
        "kind": "single",
        "func": "compute_asvspoof2021_la",
        "scores_path": "/home/kirill/AASIST3.1/metadatas/HUB_ASVspoof2021_LA_eval/",
        "dataset_root": "/home/kirill/mnt/users_4tb/datasets/ASVspoof2021_LA_eval/",
    },
    # ASVspoof5 dev
    {
        "name": "asvspoof5_dev",
        "kind": "single",
        "func": "compute_asvspoof5_D",
        "scores_path": "/home/kirill/AASIST3.1/metadatas/HUB_asvspoof5_D/",
        "dataset_root": "/home/kirill/mnt/users_4tb/datasets/asvspoof5/",
    },


    # CD-ADD Libri
    {
        "name": "cd_add_libri",
        "kind": "single",
        "func": "compute_cd_add_dev",
        "scores_path": "/home/kirill/AASIST3.1/metadatas/cd-add_dataset_LibriTTS_dev-clean/",
        "dataset_root": "/home/kirill/mnt/users_4tb/datasets/cd-add/",
    },

    # Emofake dev
    {
        "name": "emofake_dev",
        "kind": "single",
        "func": "compute_emofake_dev",
        "scores_path": "/home/kirill/AASIST3.1/metadatas/emofake_dev_1/",
        "dataset_root": "/home/kirill/mnt/users_4tb/datasets/emofake/",
    },

    # Librivoc (LibriSeVoc) dev
    {
        "name": "librivoc",
        "kind": "single",
        "func": "compute_librivoc",
        "scores_path": "/home/kirill/AASIST3.1/metadatas/librivoc_dev/",
        "dataset_root": "/home/kirill/mnt/users_4tb/datasets/librivoc/",  # не используется напрямую, но оставим
    },

    # ADD 2022 track3 R1
    {
        "name": "add22_track3_R1",
        "kind": "single",
        "func": "compute_add22track31test",
        "scores_path": "/home/kirill/AASIST3.1/metadatas/hub_add22track31test/",
        "dataset_root": "/home/kirill/mnt/users_4tb/datasets/add22track31test/",
    },

    # ADD 2022 track3 R2
    {
        "name": "add22_track3_R2",
        "kind": "single",
        "func": "compute_add22track32test",
        "scores_path": "/home/kirill/AASIST3.1/metadatas/hub_add22track32test/",
        "dataset_root": "/home/kirill/mnt/users_4tb/datasets/add22track32test/",
    },

    # ADD 2022 track1 test
    {
        "name": "add22_track1_test",
        "kind": "single",
        "func": "compute_add22_test",
        "scores_path": "/home/kirill/AASIST3.1/metadatas/add_2022_t/",
        "dataset_root": "/home/kirill/mnt/users_4tb/datasets/add2022/",
    },

    # ADD 2023 Track1.2 test R1
    {
        "name": "add23_track12_testR1",
        "kind": "single",
        "func": "compute_add23track12testr1",
        "scores_path": "/home/kirill/AASIST3.1/metadatas/hub_add23_track12_test_r1/",
        "dataset_root": "/home/kirill/mnt/users_4tb/datasets/add23_track12_test_r1/",
    },

    # ADD 2023 Track1.2 test R2
    {
        "name": "add23_track12_testR2",
        "kind": "single",
        "func": "compute_add23track12testr2",
        "scores_path": "/home/kirill/AASIST3.1/metadatas/hub_add23_track12_test_r2/",
        "dataset_root": "/home/kirill/mnt/users_4tb/datasets/add23_track12_test_r2/",
    },

    # ASVspoof2019 LA eval
    {
        "name": "asvspoof2019_eval",
        "kind": "single",
        "func": "compute_asvspoof2019_eval",
        "scores_path": "/home/kirill/AASIST3.1/metadatas/HUB_asvspoof2019_T/",
        "dataset_root": "/home/kirill/mnt/users_4tb/datasets/asvspoof2019/",
    },
    # ASVspoof 5 eval
    {
        "name": "asvspoof5_eval",
        "kind": "single",
        "func": "compute_asvspoof5_eval",
        "scores_path": "/home/kirill/AASIST3.1/metadatas/HUB_asvspoof5_T/",  # ПАПКА с json‑скорами
        "dataset_root": "/home/kirill/mnt/users_4tb/datasets/asvspoof5/",                     # как ты передаёшь в parse_json_single раньше
    },
    # CD-ADD TED
    {
        "name": "cd_add_ted",
        "kind": "single",
        "func": "compute_cd_add_ted",
        "scores_path": "/home/kirill/AASIST3.1/metadatas/cd-add_dataset_ted/",
        "dataset_root": "/home/kirill/mnt/users_4tb/datasets/cd-add/",
    },

    # DFAAD (dfadd)
    {
        "name": "dfaad",
        "kind": "single",
        "func": "compute_dfadd",
        "scores_path": "/home/kirill/AASIST3.1/metadatas/dfaad/",
        "dataset_root": "/home/kirill/mnt/users_4tb/datasets/dfadd/",
    },

    # Emofake test
    {
        "name": "emofake_test",
        "kind": "single",
        "func": "compute_emofake_eval",
        "scores_path": "/home/kirill/AASIST3.1/metadatas/emofake_test/",
        "dataset_root": "/home/kirill/mnt/users_4tb/datasets/emofake/",
    },

    # Russian eleven labs
    {
        "name": "russian_eleven_labs",
        "kind": "combined",
        "func": "compute_combined",
        "path0": "/home/kirill/AASIST3.1/metadatas/hub_openstt_plus_plus/",
        "path1": "/home/kirill/AASIST3.1/metadatas/ours_11labs_TEST_SUBSET_11labs/",
    },

    # In_the_wild
    {
        "name": "in_the_wild",
        "kind": "single",
        "func": "compute_in_the_wild",
        "scores_path": "/home/kirill/AASIST3.1/metadatas/hub_release_in_the_wild/",
        "dataset_root": "/home/kirill/mnt/users_4tb/datasets/release_in_the_wild/",
    },
    # disarthria
    {
        "name": "disarthria",
        "kind": "combined",
        "func": "compute_combined",
        "path0": "/home/kirill/AASIST3.1/metadatas/hub_HDS/",
        "path1": "/home/kirill/AASIST3.1/metadatas/HUB_synthetic_dysarthria/",
    },

    # Librivoc (LibriSeVoc) test
    {
        "name": "librivoc",
        "kind": "single",
        "func": "compute_librivoc",
        "scores_path": "/home/kirill/AASIST3.1/metadatas/librivoc_test/",
        "dataset_root": "/home/kirill/mnt/users_4tb/datasets/librivoc/",  # не используется напрямую, но оставим
    },

    # Sonar
    {
        "name": "sonar",
        "kind": "single",
        "func": "compute_sonar",
        "scores_path": "/home/kirill/AASIST3.1/metadatas/hub_sonar/",
        "dataset_root": "/home/kirill/mnt/users_4tb/datasets/sonar/",
    },

    # Wukong (через CSV)
    {
        "name": "wukong",
        "kind": "single",
        "func": "compute_wukong",
        "scores_path": "/home/kirill/AASIST3.1/metadatas/HUB_wukong/",  # папка с json‑скорами
        "dataset_root": "/home/kirill/mnt/users_4tb/datasets/antispoofing_dataframes/audio_dataset_wukong.csv",
    },

    # Пример combined‑датасета (если нужно)
    
]


# ---------------------------------------------------------------------------
# Global storage for aggregated labels/predictions
# ---------------------------------------------------------------------------

# Canonical model names we track (will be matched by substring in JSON filename)
MODEL_NAMES = [
    "aasist3",
    "df_arena_1b",
    "df_arena_500",
    "res2tcn",
    "rescaps",
    "sls",
    "SSL_AASIST",
    "tcm_add",
    "nes2net",
    "w2v2_1b",
    "w2v2_300",
]

# model_name -> list of labels / predictions across ALL datasets
ALL_LABELS: Dict[str, List[int]] = defaultdict(list)
ALL_PREDS: Dict[str, List[float]] = defaultdict(list)


def resolve_model_name(json_path: Path) -> str | None:
    """
    Map a JSON filename to a canonical model name using substring matching.

    - Lowercases stem and model names.
    - If several names match, prefers exact equality with stem, otherwise first match.
    - Returns None if no known model name is found in the filename.
    """
    stem = json_path.stem.lower()
    matches = [m for m in MODEL_NAMES if m.lower() in stem]
    if not matches:
        return None

    exact = [m for m in matches if stem == m.lower()]
    if exact:
        return exact[0]
    return matches[0]


# ---------------------------------------------------------------------------
# Monkey‑patched evaluation functions
# ---------------------------------------------------------------------------

def aggregate_evaluate_scores(
    files_list,
    label_dict: Dict[str, int],
    alias_fn: Callable[[str], str],
    skip_missing: bool = True,
):
    """
    Replacement for parse_json_single.evaluate_scores.

    Instead of computing EER per JSON file, it aggregates labels/predictions
    for each model into global dicts ALL_LABELS / ALL_PREDS.
    """
    for model_score_file in files_list:
        labels, predicts = [], []
        with open(str(model_score_file), "r") as file:
            scores = json.load(file)

        for k, v in tqdm(list(scores.items()), leave=False):
            try:
                alias = alias_fn(k)
                label = label_dict[alias]
            except (KeyError, ValueError):
                if skip_missing:
                    continue
                raise
            labels.append(label)
            predicts.append(float(v))

        model_name = resolve_model_name(Path(model_score_file))
        if model_name is None:
            # Unknown JSON filename pattern; skip aggregation for this file
            print(f"[WARN] Could not resolve model name from {model_score_file.name}, skipped.")
            continue

        ALL_LABELS[model_name].extend(labels)
        ALL_PREDS[model_name].extend(predicts)


def aggregate_evaluate_combined_scores(
    combined_files_list,
    label_dict: Dict[str, int],
    alias_fn: Callable[[str], str],
    skip_missing: bool = True,
):
    """
    Replacement for parse_json_single.evaluate_combined_scores.

    Works similarly to aggregate_evaluate_scores but for combined mode
    where combined_files_list is (json_file_path, combined_scores_dict).
    """
    for json_file_path, scores in combined_files_list:
        labels, predicts = [], []

        for k, v in tqdm(list(scores.items()), leave=False):
            try:
                alias = alias_fn(k)
                label = label_dict[alias]
            except (KeyError, ValueError):
                if skip_missing:
                    continue
                raise
            labels.append(label)
            predicts.append(float(v))

        model_name = resolve_model_name(Path(json_file_path))
        if model_name is None:
            print(f"[WARN] Could not resolve model name from {json_file_path.name}, skipped.")
            continue

        ALL_LABELS[model_name].extend(labels)
        ALL_PREDS[model_name].extend(predicts)


# ---------------------------------------------------------------------------
# Main logic
# ---------------------------------------------------------------------------

def run_for_dataset(cfg: dict) -> None:
    """Run one dataset config and aggregate labels/preds."""
    kind = cfg["kind"]
    name = cfg["name"]

    print("=" * 80)
    print(f"Processing dataset: {name} (kind={kind})")

    if kind == "single":
        func_name = cfg["func"]
        scores_path = Path(cfg["scores_path"])
        dataset_root = cfg["dataset_root"]

        if not scores_path.is_dir():
            raise ValueError(f"scores_path is not a directory: {scores_path}")

        files_list = [p for p in scores_path.iterdir() if p.is_file() and p.suffix == ".json"]
        if not files_list:
            print(f"No JSON files found in {scores_path}, skipping dataset {name}")
            return

        func = getattr(pjs, func_name, None)
        if func is None:
            raise ValueError(f"Function '{func_name}' not found in parse_json_single")

        # This will call our monkey‑patched aggregate_evaluate_scores
        func(files_list, dataset_root)

    elif kind == "combined":
        # For combined kind we always use compute_combined
        path0 = cfg["path0"]
        path1 = cfg["path1"]
        pjs.compute_combined(path0, path1)
    else:
        raise ValueError(f"Unknown dataset kind: {kind}")


def compute_overall_eer() -> None:
    """Compute and print overall EER per model after all datasets are processed."""
    if not ALL_LABELS:
        print("No labels were collected. Check DATASETS configuration.")
        return

    print("\n" + "=" * 80)
    print("Overall EER per model")
    print("=" * 80)

    for model_name in sorted(ALL_LABELS.keys()):
        labels = np.array(ALL_LABELS[model_name], dtype=float)
        preds = np.array(ALL_PREDS[model_name], dtype=float)

        if labels.size == 0:
            print(f"{model_name}: no valid samples, skipping")
            continue

        unique_labels = np.unique(labels)
        if unique_labels.size < 2:
            # Only zeros or only ones -> ROC/EER is undefined
            print(
                f"{model_name}: only one class present in labels "
                f"({unique_labels[0]}), EER is undefined -> skipped"
            )
            continue

        try:
            eer, _ = pjs.compute_eer(labels, preds)
            print(f"{model_name}: EER = {eer * 100:.4f}%  (N = {labels.size})")
        except Exception as e:
            print(f"{model_name}: failed to compute EER due to error: {e}")


def main():
    # Monkey‑patch evaluation functions in parse_json_single
    pjs.evaluate_scores = aggregate_evaluate_scores  # type: ignore[assignment]
    pjs.evaluate_combined_scores = aggregate_evaluate_combined_scores  # type: ignore[assignment]

    if not DATASETS:
        print("DATASETS list is empty. Edit compute_overall_eer.py and add your datasets.")
        return

    for cfg in DATASETS:
        run_for_dataset(cfg)

    compute_overall_eer()


if __name__ == "__main__":
    main()


