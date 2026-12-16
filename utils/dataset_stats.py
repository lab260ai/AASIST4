import os
import pandas as pd
import argparse
from utils import format_label


def main(args):
    ds_names = os.listdir(args.root_dir)
    general_spoof = 0
    general_bonafide = 0
    for ds_name in ds_names:
        ds_stats = {}
        ds_path = os.path.join(args.root_dir, ds_name)
        ds = pd.read_csv(ds_path)
        ds["label"] = ds["label"].apply(lambda x: format_label(x))

        ds_stats["n_spoof"] = ds[ds["label"] == 0].shape[0]
        ds_stats["n_bonafide"] = ds[ds["label"] == 1].shape[0]

        ds_stats["spoof_ratio"] = ds_stats["n_spoof"] / (ds_stats["n_spoof"] + ds_stats["n_bonafide"])
        ds_stats["bonafide_ratio"] = ds_stats["n_bonafide"] / (ds_stats["n_spoof"] + ds_stats["n_bonafide"])

        general_spoof += ds_stats["n_spoof"]
        general_bonafide += ds_stats["n_bonafide"]

        with open(os.path.join(args.output_dir, f"{ds_name}.txt"), "w") as f:
            f.write(f"n_spoof: {ds_stats['n_spoof']}\n")
            f.write(f"n_bonafide: {ds_stats['n_bonafide']}\n")
            f.write(f"spoof_ratio: {ds_stats['spoof_ratio']}\n")
            f.write(f"bonafide_ratio: {ds_stats['bonafide_ratio']}\n")

    general_stats = {}
    general_stats["n_spoof"] = general_spoof
    general_stats["n_bonafide"] = general_bonafide
    general_stats["spoof_ratio"] = general_spoof / (general_spoof + general_bonafide)
    general_stats["bonafide_ratio"] = general_bonafide / (general_spoof + general_bonafide)
    with open(os.path.join(args.output_dir, "general_stats.txt"), "w") as f:
        f.write(f"n_spoof: {general_stats['n_spoof']}\n")
        f.write(f"n_bonafide: {general_stats['n_bonafide']}\n")
        f.write(f"spoof_ratio: {general_stats['spoof_ratio']}\n")
        f.write(f"bonafide_ratio: {general_stats['bonafide_ratio']}\n")
    print(general_stats)



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    main(args)
