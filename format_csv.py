import os
import pandas as pd

name = "/data/home/maslov/maslov/AASIST3.1/tts_range_csvs/1984-2025.csv"
datasets_root = "/data/additional/DATASETS/audio/"

df = pd.read_csv(name)

df["audio_path"] = df["audio_path"].str.replace(
    "/mnt/datasets/",
    datasets_root,
    regex=False,
)
df["audio_path"] = df["audio_path"].str.replace(
    "petrichorwq-DECRO-dataset-6fc9884",
    "DECRO",
    regex=False,
)
df["audio_path"] = df["audio_path"].str.replace(
    "dataset_spoof_multilingual_nda",
    "dataset_spoof_nda",
    regex=False,
)

rows_before = len(df)

exists_mask = df["audio_path"].map(
    lambda path: isinstance(path, str) and os.path.isfile(path)
)

missing_paths = df.loc[~exists_mask, "audio_path"].dropna()

missing_datasets = {
    path[len(datasets_root):].split("/", 1)[0]
    for path in missing_paths
    if isinstance(path, str) and path.startswith(datasets_root)
}

print("Датасеты с отсутствующими аудиофайлами:")

for dataset in sorted(missing_datasets):
    print(dataset)

df = df.loc[exists_mask].copy()
df.to_csv(name, index=False)

print(f"\nСтрок до фильтрации: {rows_before}")
print(f"Строк после фильтрации: {len(df)}")
print(f"Удалено строк: {rows_before - len(df)}")
