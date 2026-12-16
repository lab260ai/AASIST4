#!/usr/bin/env python3
"""
Comprehensive unittest for loading all datasets (Hydra version).

This version runs within Hydra, allowing automatic resolution of
${hydra:...} and other interpolation variables.

Usage:
    python test_all_datasets_hydra.py subset=train
"""

import logging
import sys
import traceback
from pathlib import Path
from typing import Dict, Any
import os

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from omegaconf import DictConfig, OmegaConf
import hydra

# Import project modules
from data.datasets import get_dataset
from dotenv import load_dotenv
load_dotenv()


class DatasetTester:
    """Test all datasets for loading success and metadata validation."""

    def __init__(self, subset: str, cfg: DictConfig, output_dir: Path):
        self.subset = subset
        self.cfg = cfg
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)

        self.logger = self.setup_logging()

        self.dataset_configs = self.load_dataset_configs()
        self.correct_datasets = []
        self.corrupted_datasets = []

    def setup_logging(self):
        """Setup logging configuration."""
        log_file = self.output_dir / f"dataset_test_{self.subset}.log"
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler(sys.stdout),
            ],
        )
        return logging.getLogger(__name__)

    def load_dataset_configs(self) -> Dict[str, Any]:
        """Extract dataset configurations from the Hydra config."""
        try:
            self.logger.info("Loading dataset configs from Hydra config...")

            # Resolve all interpolations (Hydra already does this)
            cfg = OmegaConf.to_container(self.cfg, resolve=True)

            data_cfg = cfg.get("data", {})
            subset_cfg = data_cfg.get(self.subset, {})

            if not subset_cfg:
                self.logger.warning(f"No datasets found for subset: {self.subset}")
                return {}

            self.logger.info(f"Found {len(subset_cfg)} datasets to test.")
            return subset_cfg

        except Exception as e:
            self.logger.error(f"Failed to load configuration: {e}")
            self.logger.error(traceback.format_exc())
            return {}

    def test_dataset_loading(self, dataset_name: str, dataset_config: Dict[str, Any]) -> Dict[str, Any]:
        """Test loading a single dataset."""
        result = {
            "dataset_name": dataset_name,
            "total_files": 0,
            "loaded_files": 0,
            "failed_files": 0,
            "is_meta_empty": True,
            "init_success": False,
            "error_message": None,
        }

        try:
            self.logger.info(f"Testing dataset: {dataset_name}")

            dataset_class = get_dataset(dataset_name)
            test_config = dataset_config.copy()
            test_config.update(
                {
                    "apply_codec": False,
                    "apply_augs": False,
                    "codec_prob": 0.0,
                    "aug_cfg": None,
                    "save_annot": True,
                    "subset": self.subset,
                }
            )

            dataset = dataset_class(**test_config)
            result["init_success"] = True

            if hasattr(dataset, "metadata") and dataset.metadata is not None:
                result["total_files"] = len(dataset.metadata)
                result["is_meta_empty"] = len(dataset.metadata) == 0

                if not result["is_meta_empty"]:
                    dataloader = DataLoader(
                        dataset, batch_size=1, shuffle=False, num_workers=16, pin_memory=False
                    )

                    for batch_idx, (audio, label) in enumerate(
                        tqdm(dataloader, desc=f"Testing {dataset_name} files", leave=False)
                    ):
                        try:
                            if audio is not None and label is not None:
                                result["loaded_files"] += 1
                            else:
                                result["failed_files"] += 1
                        except Exception as e:
                            result["failed_files"] += 1
                            self.logger.warning(f"Failed to load file {batch_idx} in {dataset_name}: {e}")

            else:
                result["is_meta_empty"] = True
                self.logger.warning(f"Dataset {dataset_name} has no metadata")

        except Exception as e:
            result["error_message"] = str(e)
            self.logger.error(f"Failed to test dataset {dataset_name}: {e}")
            self.logger.error(traceback.format_exc())

        return result

    def run_all_tests(self):
        """Run tests on all datasets."""
        self.logger.info(f"Starting dataset tests for {self.subset} subset")

        for dataset_name, dataset_config in tqdm(
            self.dataset_configs.items(), desc=f"Testing {self.subset} datasets"
        ):
            result = self.test_dataset_loading(dataset_name, dataset_config)

            if (
                result["init_success"]
                and not result["is_meta_empty"]
                and result["failed_files"] == 0
            ):
                self.correct_datasets.append(dataset_name)
            else:
                self.corrupted_datasets.append(result)

        self.logger.info(f"Completed testing {len(self.dataset_configs)} datasets")

    def save_results(self):
        """Save test results to files."""
        correct_file = self.output_dir / "correct_datasets.txt"
        with open(correct_file, "w") as f:
            for name in self.correct_datasets:
                f.write(f"{name}\n")

        corrupted_file = self.output_dir / "corrupted.txt"
        with open(corrupted_file, "w") as f:
            f.write("dataset_name,total_files,loaded_files,failed_files,is_meta_empty\n")
            for r in self.corrupted_datasets:
                f.write(
                    f"{r['dataset_name']},{r['total_files']},{r['loaded_files']},{r['failed_files']},{r['is_meta_empty']}\n"
                )

        self.logger.info(f"Results saved to {self.output_dir}")
        print(f"\n=== Dataset Test Results for {self.subset.upper()} ===")
        print(f"Correct datasets: {len(self.correct_datasets)}")
        print(f"Corrupted datasets: {len(self.corrupted_datasets)}")
        print(f"Results saved to: {self.output_dir}")


@hydra.main(config_path=os.getenv("CONFIG_PATH"), config_name='config', version_base="1.1")
def main(cfg: DictConfig):
    """Hydra entry point."""
    subset = cfg.get("subset", "train")
    output_dir = cfg.get("output_dir", "./dataset_test_results")

    tester = DatasetTester(subset=subset, cfg=cfg, output_dir=output_dir)
    tester.run_all_tests()
    tester.save_results()


if __name__ == "__main__":
    main()
