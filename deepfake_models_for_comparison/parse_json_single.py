import argparse, json
from pathlib import Path
from typing import Callable, Dict

import numpy as np
import polars as pl
import sklearn.metrics
from torch import threshold
from tqdm import tqdm

def compute_eer(label, pred, positive_label=1) -> tuple[float, float]:
    # all fpr, tpr, fnr, fnr, threshold are lists (in the format of np.array)
    fpr, tpr, threshold = sklearn.metrics.roc_curve(label, pred, pos_label=positive_label)
    fnr = 1 - tpr

    # Find the index where fnr and fpr are closest (EER point)
    # Note: threshold array has length len(fpr) - 1, so we need to handle indexing correctly
    diff = np.absolute((fnr - fpr))
    eer_idx = np.nanargmin(diff)
    
    # The threshold array corresponds to thresholds between consecutive ROC curve points
    # For the EER point, we use the threshold at the corresponding index
    # If eer_idx is at the last position, we use the last threshold
    if eer_idx >= len(threshold):
        eer_idx = len(threshold) - 1
    eer_threshold = threshold[eer_idx]

    # theoretically eer from fpr and eer from fnr should be identical but they can be slightly differ in reality
    eer_1 = fpr[eer_idx]
    eer_2 = fnr[eer_idx]

    # return the mean of eer from fpr and from fnr
    eer = (eer_1 + eer_2) / 2
    return eer, eer_threshold


def evaluate_scores(
    files_list,
    label_dict: Dict[str, int],
    alias_fn: Callable[[str], str],
    skip_missing: bool = True,
):
    for model_score_file in files_list:
        labels, inverted_labels, predicts = [], [], []
        with open(str(model_score_file), 'r') as file:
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
            inverted_labels.append(abs(1 - label))
            predicts.append(float(v))
        labels = np.array(labels)
        inverted_labels = np.array(inverted_labels)
        predicts = np.array(predicts)

        eer, threshold = compute_eer(labels, predicts)
        inverted_eer, inverter_threshold = compute_eer(inverted_labels, predicts)
        print("=================================================")
        print(str(model_score_file).split("/")[-1].replace(".json", ""))
        print("EER: ", eer * 100)
        print("threshold: ", threshold)
        print("Inverted EER: ", inverted_eer * 100)
        print("shape: ", labels.shape, predicts.shape)


def compute_asvspoof5_eval(files_list, dataset_root):
    trial_path = dataset_root + "last_eval/ASVspoof5.eval.track_1.tsv"
    label_dict = {}
    with open(trial_path, 'r') as file:
        for i in file.readlines():
            _, file_name, _, _, _, _, _, _, label, _ = i.split()
            label = 1 if label == "spoof" else 0
            label_dict[file_name] = label
    print('trials loaded')

    evaluate_scores(
        files_list,
        label_dict,
        alias_fn=lambda k: k.split("/")[-1].replace(".flac", ""),
    )


def compute_asvspoof2019_dev(files_list, dataset_root):
    trial_path = dataset_root + "LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt"
    label_dict = {}
    print(trial_path)
    with open(trial_path, 'r') as file:
        # print(len(file.readlines()))
        for i in file.readlines():
            try:
                _, file_name, _, _, label = i.split()
                label = 1 if label == "spoof" else 0
                label_dict[file_name] = label
            except:
                pass
    print('trials loaded')

    evaluate_scores(
        files_list,
        label_dict,
        alias_fn=lambda k: k.split("/")[-1].replace(".flac", ""),
    )

def compute_asvspoof2019_eval(files_list, dataset_root):
    trial_path = dataset_root + "LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt"
    label_dict = {}
    with open(trial_path, 'r') as file:
        for i in file.readlines():
            _, file_name, _, _, label = i.split()
            label = 1 if label == "spoof" else 0
            label_dict[file_name] = label
    print('trials loaded')

    evaluate_scores(
        files_list,
        label_dict,
        alias_fn=lambda k: k.split("/")[-1].replace(".flac", ""),
    )

def compute_asvspoof2021_df(files_list, dataset_root):
    trial_path = dataset_root + "trial_metadata.txt"
    label_dict = {}
    with open(trial_path, 'r') as file:
        for i in file.readlines():
            _, file_name, _, _, _, label, _, _, _, _ ,_,_,_= i.split()
            label = 1 if label == "spoof" else 0
            label_dict[file_name] = label
    print('trials loaded')

    evaluate_scores(
        files_list,
        label_dict,
        alias_fn=lambda k: k.split("/")[-1].replace(".flac", ""),
    )

def compute_asvspoof2021_la(files_list, dataset_root):
    trial_path = dataset_root + "trial_metadata.txt"
    label_dict = {}
    with open(trial_path, 'r') as file:
        for i in file.readlines():
            _, file_name, _, _, _, label, _, _= i.split()
            label = 1 if label == "spoof" else 0
            label_dict[file_name] = label
    print('trials loaded')

    evaluate_scores(
        files_list,
        label_dict,
        alias_fn=lambda k: k.split("/")[-1].replace(".flac", ""),
    )

def compute_asvspoof5_D(files_list, dataset_root):
    trial_path = dataset_root + "ASVspoof5.dev.tsv"
    label_dict = {}
    with open(trial_path, 'r') as file:
        for i in file.readlines():
            _, file_name, _, _, _, _, _, _, label, _= i.split()
            label = 1 if label == "spoof" else 0
            label_dict[file_name] = label

    evaluate_scores(
        files_list,
        label_dict,
        alias_fn=lambda k: k.split("/")[-1].replace(".flac", ""),
    )

def compute_dfadd(files_list, dataset_root):
    trial_path = Path(dataset_root)
    label_dict = {}
    files_in_dataset = list(trial_path.rglob("*"))
    for path in tqdm(files_in_dataset):
        if not path.is_file(): continue
        parts = path.parts
        i = parts.index("dfadd")
        subpath = str(Path(*parts[i:]))
        label = 0 if "VCTK" in subpath else 1
        label_dict[subpath] = label
    print('trials loaded')

    def alias_fn(k):
        parts = Path(k).parts
        idx = parts.index('dfadd')
        return str(Path(*parts[idx:]))

    evaluate_scores(files_list, label_dict, alias_fn=alias_fn, skip_missing=False)

def compute_emofake_eval(files_list, dataset_root):
    trial_path = dataset_root + "test/label.txt"
    label_dict = {}
    with open(trial_path, 'r') as file:
        for i in file.readlines():
            file_name, label = i.split()
            label = 1 if label == "spoof" else 0
            label_dict[file_name] = label
    print('trials loaded')

    evaluate_scores(
        files_list,
        label_dict,
        alias_fn=lambda k: k.split("/")[-1],
    )

def compute_emofake_dev(files_list, dataset_root):
    trial_path = dataset_root + "dev/label.txt"
    label_dict = {}
    with open(trial_path, 'r') as file:
        for i in file.readlines():
            file_name, label = i.split()
            label = 1 if label == "spoof" else 0
            label_dict[file_name] = label
    print('trials loaded')

    evaluate_scores(
        files_list,
        label_dict,
        alias_fn=lambda k: k.split("/")[-1],
    )


def compute_add22track31test(files_list, dataset_root):
    trial_path = dataset_root + "track3_R1_label.txt"
    label_dict = {}
    with open(trial_path, 'r') as file:
        for i in file.readlines():
            file_name, label = i.split()
            label = 1 if label == "fake" else 0
            label_dict[file_name] = label
    print('trials loaded')

    evaluate_scores(
        files_list,
        label_dict,
        alias_fn=lambda k: k.split("/")[-1],
    )

def compute_add22track32test(files_list, dataset_root):
    trial_path = dataset_root + "track3_R2_label.txt"
    label_dict = {}
    with open(trial_path, 'r') as file:
        for i in file.readlines():
            file_name, label, _ = i.split()
            label = 1 if label == "fake" else 0
            label_dict[file_name] = label
    print('trials loaded')

    evaluate_scores(
        files_list,
        label_dict,
        alias_fn=lambda k: k.split("/")[-1],
    )

def compute_add23track12testr1(files_list, dataset_root):
    trial_path = dataset_root + "Track1.2/testR1/label.txt"
    label_dict = {}
    with open(trial_path, 'r') as file:
        for i in file.readlines():
            file_name, label = i.split()
            label = 1 if label == "fake" else 0
            label_dict[file_name] = label
    print('trials loaded')

    evaluate_scores(
        files_list,
        label_dict,
        alias_fn=lambda k: k.split("/")[-1],
    )

def compute_add23track12testr2(files_list, dataset_root):
    trial_path = dataset_root + "Track1.2/testR2/label.txt"
    label_dict = {}
    with open(trial_path, 'r') as file:
        for i in file.readlines():
            file_name, label = i.split()
            label = 1 if label == "fake" else 0
            label_dict[file_name] = label
    print('trials loaded')

    evaluate_scores(
        files_list,
        label_dict,
        alias_fn=lambda k: k.split("/")[-1],
    )

def compute_add23track12train_dev(files_list, dataset_root):
    trial_path = dataset_root + "Track1.2/dev/label.txt"
    label_dict = {}
    with open(trial_path, 'r') as file:
        for i in file.readlines():
            file_name, label = i.split()
            label = 1 if label == "fake" else 0
            label_dict[file_name] = label
    print('trials loaded')

    evaluate_scores(
        files_list,
        label_dict,
        alias_fn=lambda k: k.split("/")[-1],
    )


def compute_add22_test(files_list, dataset_root):
    trial_path = dataset_root + "track1_label.txt"
    label_dict = {}
    with open(trial_path, 'r') as file:
        for i in file.readlines():
            file_name, label = i.split()
            label = 1 if label == "fake" else 0
            label_dict[file_name] = label
    print('trials loaded')

    evaluate_scores(
        files_list,
        label_dict,
        alias_fn=lambda k: k.split("/")[-1],
    )


def compute_add22_dev(files_list, dataset_root):
    trial_path = dataset_root + "ADD_train_dev/label/dev_label.txt"
    label_dict = {}
    with open(trial_path, 'r') as file:
        for i in file.readlines():
            file_name, label = i.split()
            label = 1 if label == "fake" else 0
            label_dict[file_name] = label
    print('trials loaded')

    evaluate_scores(
        files_list,
        label_dict,
        alias_fn=lambda k: k.split("/")[-1],
    )

def compute_in_the_wild(files_list, dataset_root):
    trial_path = dataset_root + "meta.csv"
    label_dict = {}
    flag=0
    with open(trial_path, 'r') as file:
        for i in file.readlines():
            if flag==0:
                flag=1
                continue
            file_name,_, label = i.split(",")
            label = 1 if label.strip() == "spoof" else 0
            label_dict[file_name] = label
    print('trials loaded')


    evaluate_scores(
        files_list,
        label_dict,
        alias_fn=lambda k: k.split("/")[-1],
    )

def compute_sonar(files_list, dataset_root):
    trial_path = Path(dataset_root)
    label_dict = {}
    files_in_dataset = list(trial_path.rglob("*"))
    for path in tqdm(files_in_dataset):
        if not path.is_file(): continue
        parts = path.parts
        i = parts.index("sonar")
        subpath = str(Path(*parts[i:]))
        label = 0 if "real_samples" in subpath else 1
        label_dict[subpath] = label
    print('trials loaded')

    def alias_fn(k):
        parts = Path(k).parts
        idx = parts.index('sonar')
        return str(Path(*parts[idx:]))

    evaluate_scores(files_list, label_dict, alias_fn=alias_fn, skip_missing=False)


def compute_cd_add_dev(files_list, dataset_root):
    trial_path1 = Path(dataset_root) / Path("dataset_LibriTTS") / Path("dev-clean")
    trial_path2 = Path(dataset_root) / Path("dataset_LibriTTS") / Path("test-clean")
    label_dict = {}
    files_in_dataset = list(trial_path1.rglob("*")) + list(trial_path2.rglob("*"))
    for path in tqdm(files_in_dataset):
        if not path.is_file(): continue
        parts = path.parts
        i = parts.index("dataset_LibriTTS")
        subpath = str(Path(*parts[i:]))
        label = 0 if "real" in subpath else 1
        label_dict[subpath] = label
    print('trials loaded')

    def alias_fn(k):
        parts = Path(k).parts
        idx = parts.index('dataset_LibriTTS')
        return str(Path(*parts[idx:]))

    evaluate_scores(files_list, label_dict, alias_fn=alias_fn, skip_missing=False)

def compute_cd_add_ted(files_list, dataset_root):
    trial_path1 = Path(dataset_root) / Path("dataset_ted")
    label_dict = {}
    files_in_dataset = list(trial_path1.rglob("*"))
    for path in tqdm(files_in_dataset):
        if not path.is_file(): continue
        parts = path.parts
        i = parts.index("dataset_ted")
        subpath = str(Path(*parts[i:]))
        label = 0 if "real" in subpath else 1
        label_dict[subpath] = label
    print('trials loaded')

    def alias_fn(k):
        parts = Path(k).parts
        idx = parts.index('dataset_ted')
        return str(Path(*parts[idx:]))

    evaluate_scores(files_list, label_dict, alias_fn=alias_fn, skip_missing=False)

def compute_librivoc(files_list, dataset_root):
    def alias_fn(k):
        parts = Path(k).parts
        idx = parts.index('LibriSeVoc')
        return str(Path(*parts[idx:]))
    
    label_dict = {}
    # Process all JSON files in files_list to extract file paths
    for model_score_file in files_list:
        with open(str(model_score_file), 'r') as file:
            scores = json.load(file)
        for k in tqdm(scores.keys(), leave=False):
            # Extract filename from path
            path = Path(k)
            file_name = path.name
            # Check if filename contains "_gen" - if yes, label=1, else label=0
            label = 1 if "_gen" in file_name else 0
            # Apply alias_fn to get relative path and use it as key
            try:
                alias = alias_fn(k)
                label_dict[alias] = label
            except (ValueError, IndexError):
                # If LibriSeVoc not found in path, skip
                continue
    print('trials loaded')

    evaluate_scores(files_list, label_dict, alias_fn=alias_fn, skip_missing=False)


def compute_wukong(files_list, dataset_root):
    """
    Evaluate Wukong dataset using CSV metadata file.
    
    Expected CSV path (dataset_root):
        /home/kirill/mnt/users_4tb/datasets/antispoofing_dataframes/audio_dataset_wukong.csv
    
    CSV columns (at least):
        - file_path: absolute path to audio file
        - bonafide_spoof: 'bonafide' or 'spoof'
    
    Label convention:
        bonafide -> 0
        spoof    -> 1
    """
    csv_path = Path(dataset_root)
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pl.read_csv(csv_path)

    if "file_path" not in df.columns or "bonafide_spoof" not in df.columns:
        raise ValueError(
            "CSV must contain 'file_path' and 'bonafide_spoof' columns "
            f"(got columns: {list(df.columns)})"
        )

    label_dict: Dict[str, int] = {}

    # Prefix in CSV and possible prefixes in JSON score keys
    csv_prefix = "/mnt/datasets/wukong"
    json_prefixes = [
        "/mnt/ssd1/home/basil/HUB/wukong",
        "/mnt/ssd/home/basil/audio_deepfakes_datasets/wukong",
    ]

    for row in tqdm(df.iter_rows(named=True), total=df.height):
        file_path = str(row["file_path"])
        label_str = str(row["bonafide_spoof"]).strip().lower()

        if label_str == "bonafide":
            label = 0
        elif label_str == "spoof":
            label = 1
        else:
            # Skip unknown labels to avoid silent mistakes
            continue

        # Original path as in CSV
        label_dict[file_path] = label

        # Alternative paths matching JSON prefixes, if applicable
        if file_path.startswith(csv_prefix):
            for json_prefix in json_prefixes:
                alt_path = file_path.replace(csv_prefix, json_prefix, 1)
                label_dict[alt_path] = label

    print("trials loaded")
    print(f"Total entries in CSV: {df.height}")
    print(f"Entries with labels used: {len(label_dict)}")

    # In Wukong JSON score files, we expect keys to be full file paths (possibly with one of json_prefixes)
    def alias_fn(k: str) -> str:
        return k

    evaluate_scores(files_list, label_dict, alias_fn=alias_fn, skip_missing=False)


def evaluate_combined_scores(
    combined_files_list,
    label_dict: Dict[str, int],
    alias_fn: Callable[[str], str],
    skip_missing: bool = True,
):
    """
    Evaluate scores from combined JSON files (merged from two directories).
    
    Args:
        combined_files_list: List of tuples (json_file_path, combined_scores_dict)
        label_dict: Dictionary mapping aliases to labels
        alias_fn: Function to convert full path to alias
        skip_missing: Whether to skip missing entries
    """
    for json_file_path, scores in combined_files_list:
        labels, inverted_labels, predicts = [], [], []
        # print(json_file_path)
        for k, v in tqdm(list(scores.items()), leave=False):
            try:
                alias = alias_fn(k)
                label = label_dict[alias]
            except (KeyError, ValueError):
                if skip_missing:
                    continue
                raise
            labels.append(label)
            inverted_labels.append(abs(1 - label))
            predicts.append(float(v))
        
        if len(labels) == 0:
            print(f"Warning: No valid entries found in {json_file_path}")
            continue
            
        labels = np.array(labels)
        inverted_labels = np.array(inverted_labels)
        predicts = np.array(predicts)
        # print(str(json_file_path).split("/")[-1].replace(".json", ""))

        eer, _ = compute_eer(labels, predicts)
        inverted_eer, _ = compute_eer(inverted_labels, predicts)
        print("=================================================")
        print(str(json_file_path).split("/")[-1].replace(".json", ""))
        print("EER: ", eer * 100)
        print("Inverted EER: ", inverted_eer * 100)
        print("shape: ", labels.shape, predicts.shape)


def compute_combined(path0: str, path1: str):
    """
    Combine JSON files from two directories and compute metrics.
    Files from path0 get label 0, files from path1 get label 1.
    
    Args:
        path0: Path to directory with JSON files for class 0
        path1: Path to directory with JSON files for class 1
    """
    path0 = Path(path0)
    path1 = Path(path1)
    
    if not path0.exists():
        raise ValueError(f"Path 0 does not exist: {path0}")
    if not path1.exists():
        raise ValueError(f"Path 1 does not exist: {path1}")
    
    # Find all JSON files in both directories
    json_files0 = {f.name: f for f in path0.iterdir() if f.is_file() and f.suffix == '.json'}
    json_files1 = {f.name: f for f in path1.iterdir() if f.is_file() and f.suffix == '.json'}
    
    # Find matching JSON files (files with same name in both directories)
    matching_files = set(json_files0.keys()) & set(json_files1.keys())
    
    if not matching_files:
        print(f"Warning: No matching JSON files found between {path0} and {path1}")
        print(f"Files in path0: {list(json_files0.keys())[:5]}...")
        print(f"Files in path1: {list(json_files1.keys())[:5]}...")
        return
    
    print(f"Found {len(matching_files)} matching JSON files")
    
    # Simple alias function that uses the full path as-is
    def alias_fn(k):
        return k
    
    label_dict = {}
    combined_files_list = []
    
    # Process each matching JSON file
    for json_name in tqdm(matching_files, desc="Processing JSON files"):
        json_file0 = json_files0[json_name]
        json_file1 = json_files1[json_name]
        
        # Load JSON files
        with open(json_file0, 'r') as f:
            scores0 = json.load(f)
        with open(json_file1, 'r') as f:
            scores1 = json.load(f)
        
        # Combine scores: scores0 -> label 0, scores1 -> label 1
        combined_scores = {}
        
        # Add entries from path0 (class 0)
        for k, v in scores0.items():
            combined_scores[k] = v
            label_dict[k] = 0
        
        # Add entries from path1 (class 1)
        for k, v in scores1.items():
            combined_scores[k] = v
            label_dict[k] = 1
        
        combined_files_list.append((json_file0, combined_scores))
    
    print(f"Total entries in label_dict: {len(label_dict)}")
    print(f"Class 0 entries: {sum(1 for v in label_dict.values() if v == 0)}")
    print(f"Class 1 entries: {sum(1 for v in label_dict.values() if v == 1)}")
    
    # Evaluate combined scores
    evaluate_combined_scores(combined_files_list, label_dict, alias_fn=alias_fn, skip_missing=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", help="Absolute path to folder with json for a single dataset (or path0 for combined mode)")
    parser.add_argument("ds_path", help="path to root of the dataset (or path1 for combined mode)")
    parser.add_argument("--combined", action="store_true", 
                       help="Combine two directories: path0 (class 0) and ds_path (class 1)")
    args = parser.parse_args()

    path = args.path
    ds_path = args.ds_path

    # If combined mode, process two directories
    if args.combined:
        compute_combined(path, ds_path)
        exit(0)

    files_list = [p for p in Path(path).iterdir() if p.is_file()]

    if "asvspoof5_t" in path.lower():
        compute_asvspoof5_eval(files_list, ds_path)
    elif "asvspoof2019_t" in path.lower():
        compute_asvspoof2019_eval(files_list, ds_path)
    elif "asvspoof2019_d" in path.lower():
        compute_asvspoof2019_dev(files_list, ds_path)
    elif "asvspoof2021_df" in path.lower():
        compute_asvspoof2021_df(files_list, ds_path)
    elif "asvspoof2021_la" in path.lower():
        compute_asvspoof2021_la(files_list, ds_path)
    elif "asvspoof5_d" in path.lower():
        compute_asvspoof5_D(files_list, ds_path)
    elif "dfaad" in path.lower():
        compute_dfadd(files_list, ds_path)
    elif "emofake" in path.lower() and "test" in path.lower():
        compute_emofake_eval(files_list, ds_path)
    elif "emofake" in path.lower() and "dev" in path.lower():
        compute_emofake_dev(files_list, ds_path)
    elif "add22track31test" in path.lower():
        compute_add22track31test(files_list, ds_path)
    elif "add22track32test" in path.lower():
        compute_add22track32test(files_list, ds_path)
    elif "add23_track12_test_r1" in path.lower():
        compute_add23track12testr1(files_list, ds_path)
    elif "add23_track12_test_r2" in path.lower():
        compute_add23track12testr2(files_list, ds_path)
    elif "add23_track12_train_dev" in path.lower():
        compute_add23track12train_dev(files_list, ds_path)
    elif "add_2022_t" in path.lower():
        compute_add22_test(files_list, ds_path)
    elif "add_2022_d" in path.lower():
        compute_add22_dev(files_list, ds_path)
    elif "in_the_wild" in path.lower():
        compute_in_the_wild(files_list, ds_path)
    elif "sonar" in path.lower():
        compute_sonar(files_list, ds_path)
    elif "cd-add" in path.lower() and "libri" in path.lower():
        compute_cd_add_dev(files_list, ds_path)
    elif "cd-add" in path.lower() and "ted" in path.lower():
        compute_cd_add_ted(files_list, ds_path)
    elif "librivoc" in path.lower():
        compute_librivoc(files_list, ds_path)
    elif "wukong" in path.lower():
        compute_wukong(files_list, ds_path)
    else:
        raise NotImplementedError(f"This dataset cannot be calculated")