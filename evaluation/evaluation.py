import argparse
import os
import sys
import csv

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import hydra
from hydra.utils import instantiate
from omegaconf import OmegaConf

from accelerate import Accelerator

from dataset import load_eval_datasets
from utils import produce_evaluation_file, calculate_minDCF_EER_CLLR

from torch.utils.data import DataLoader

from tqdm import tqdm

import mlop
import torch


@hydra.main(config_path=os.getenv("CONFIG_PATH"), config_name='config', version_base="1.1")
def main(cfg):
    MODEL_PATH = os.getenv("MODEL_PATH")
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def _checkpoint_eval_dir(model_path: str) -> str:
        """
        Given a checkpoint path, create an evaluation output dir:
          <run_dir>/evaluation/<checkpoint_name>

        Where <run_dir> is the parent of the 'checkpoints' directory if present.
        Falls back to: <project_root>/evaluation/<checkpoint_name>
        """
        mp = os.path.normpath(model_path)
        if os.path.isfile(mp):
            ckpt_name = os.path.splitext(os.path.basename(mp))[0]
            mp_dir = os.path.dirname(mp)  # likely .../checkpoints
        else:
            ckpt_name = os.path.basename(mp)
            mp_dir = mp  # could be .../checkpoints/step_xxx or a checkpoints dir

        checkpoints_dir = None
        if os.path.basename(mp_dir) == "checkpoints":
            checkpoints_dir = mp_dir
        elif os.path.basename(os.path.dirname(mp_dir)) == "checkpoints":
            checkpoints_dir = os.path.dirname(mp_dir)

        if checkpoints_dir is not None:
            run_dir = os.path.dirname(checkpoints_dir)
            return os.path.join(run_dir, "evaluation", ckpt_name)

        return os.path.join(project_root, "evaluation", ckpt_name)

    eval_out_dir = _checkpoint_eval_dir(MODEL_PATH) if MODEL_PATH else None

    if cfg["evaluation"]["data"]["window_slicing"] and cfg["evaluation"]["batch_size"] > 1:
        raise ValueError("batch_size > 1 with window_slicing is not supported.")
    if cfg["evaluation"]["data"]["use_tta"] and cfg["evaluation"]["batch_size"] > 1:
        raise ValueError("batch_size > 1 with use_tta is not supported.")

    accelerator = Accelerator(
        split_batches=cfg["evaluation"]["split_batch"]
    )

    run = None
    if accelerator.is_local_main_process:
        mlop_settings = mlop.Settings()
        mlop_settings.url_app = os.getenv("MLOP_URL_APP")
        mlop_settings.url_api = os.getenv("MLOP_URL_API")
        mlop_settings.url_ingest = os.getenv("MLOP_URL_INGEST")
        mlop_settings.url_py = os.getenv("MLOP_URL_PY")

        run = mlop.init(
            project=os.getenv("MLOP_PROJECT"),
            name=os.getenv("MLOP_RUN"),
            config=OmegaConf.to_container(cfg),
            settings=mlop_settings
        )
        # Use a list to store results for printing/saving if needed
        results_table = []

    datasets, path_mappings = load_eval_datasets(OmegaConf.to_container(cfg["evaluation"]["data"], resolve=True))

    dataloaders = {
        name: DataLoader(
            ds,
            batch_size=cfg["evaluation"]["batch_size"],
            num_workers=cfg["evaluation"]["num_workers"]
        ) for name, ds in datasets.items()
    }

    model = instantiate(cfg["model"])

    if os.getenv("USE_TORCH_COMPILE"):
        model = torch.compile(model)

    model.eval()

    model = accelerator.prepare(model)
    print(f"Loading checkpoint from: {MODEL_PATH}")
    if os.path.exists(os.path.join(MODEL_PATH, "model.pt")):
        weights = torch.load(os.path.join(MODEL_PATH, "model.pt"), map_location="cpu")
        model.load_state_dict(weights)

    elif os.path.isdir(MODEL_PATH):
        accelerator.load_state(MODEL_PATH)
    else:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Unknown model type: {MODEL_PATH}")

    dataloaders = {name: accelerator.prepare(dl) for name, dl in dataloaders.items()}

    for dataset_name, dataloader in tqdm(dataloaders.items()):
        path_mapping = path_mappings.get(dataset_name)
        scores_bonafide, labels, audio_paths, scores_spoof = produce_evaluation_file(
            dataloader,
            model,
            accelerator,
            cfg["evaluation"]["data"]["window_slicing"] or cfg["evaluation"]["data"]["use_tta"],
            return_details=True,
            path_mapping=path_mapping,
        )
        dcf, eer, cllr = calculate_minDCF_EER_CLLR(scores_bonafide, labels)

        if accelerator.is_local_main_process and eval_out_dir:
            os.makedirs(eval_out_dir, exist_ok=True)

            safe_dataset_name = "".join(
                c if (c.isalnum() or c in ("-", "_", ".")) else "_" for c in str(dataset_name)
            )
            csv_path = os.path.join(eval_out_dir, f"{safe_dataset_name}.csv")

            if not (len(audio_paths) == len(scores_bonafide) == len(scores_spoof)):
                print(
                    f"Warning: length mismatch for '{dataset_name}': "
                    f"paths={len(audio_paths)}, bonafide={len(scores_bonafide)}, spoof={len(scores_spoof)}. "
                    f"CSV may be misaligned."
                )

            with open(csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["audio_path", "score_spoof", "score_bonafide", "label"])
                for p, s_spoof, s_bona, l in zip(audio_paths, scores_spoof, scores_bonafide, labels):
                    writer.writerow([p, s_spoof, s_bona, l])

            print(f"Saved scores for '{dataset_name}' to: {csv_path}")

        if accelerator.is_local_main_process and run:
            # Log metrics for each dataset
            run.log({
                f"{dataset_name}/eer": eer,
                f"{dataset_name}/dcf": dcf,
                f"{dataset_name}/cllr": cllr
            })
            results_table.append({
                "dataset_name": dataset_name,
                "eer": eer,
                "dcf": dcf,
                "cllr": cllr
            })

    if accelerator.is_local_main_process and run:
        # Print results table
        print("\nEvaluation Results:")
        print(f"{'Dataset':<20} {'EER':<10} {'minDCF':<10} {'CLLR':<10}")
        print("-" * 50)
        for row in results_table:
            print(f"{row['dataset_name']:<20} {row['eer']:.4f}     {row['dcf']:.4f}     {row['cllr']:.4f}")


if __name__ == "__main__":
    main()
