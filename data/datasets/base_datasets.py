"""
Base dataset classes for audio anti-spoofing tasks.
"""
import logging
import os
from typing import Optional, Tuple, List, Dict, Any
import random

from torch.utils.data import Dataset
import torch
import torchaudio
from datasets import concatenate_datasets

import pandas as pd

from data.rawboost import RawBoostCfg
from data.codec_utils import Codecs
from data.augmentations import Augmentor

from utils import pad_random, load_audio, format_label

METADATA_ROOT = os.environ.get("METADATA_ROOT", f"{os.environ.get('PROJECT_ROOT')}/metadatas")


class BaseTrainDataset(Dataset):
    """
    Base class for all audio datasets used in anti-spoofing tasks.

    Args:
        apply_codec (bool): Whether to apply codec transformation to audio
        apply_augs (bool): Whether to apply augmentations to audio
        annot (Optional[str]): Path to pre-existing annotation file
        codec_prob (Optional[float]): Probability of applying codec transformation
        aug_cfg (Optional[Dict]): Configuration for audio augmentations
        max_audio_length (int): Maximum length of audio samples
        sr (int): Sample rate of audio
    """
    def __init__(self,
                 apply_codec: bool = False,
                 apply_augs: bool = False,
                 annot: Optional[str] = None,
                 codec_prob: Optional[float] = None,
                 aug_cfg: Optional[Dict] = None,
                 max_audio_length: int = 64600,
                 sr: int = 16000,
                 use_orig_audio_prob=0.3,
                 feature_extractor=None
    ):

        # self.max_audio_length = max_audio_length
        self.max_audio_length = max_audio_length
        self.sr = sr
        self.metadata = None

        self.apply_codec = apply_codec
        self.apply_augs = apply_augs
        self.use_orig_audio_prob = use_orig_audio_prob

        if self.apply_codec:
            self.codec_applier = Codecs(p=codec_prob)

        if self.apply_augs:
            self.augmentor = Augmentor(aug_cfg, RawBoostCfg)

    def __len__(self) -> int:
        """Return the length of the dataset."""
        if self.metadata is None:
            raise ValueError("Dataset metadata not initialized")
        return len(self.metadata)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get an audio sample and its label.

        Args:
            idx (int): Index of the sample

        Returns:
            Tuple[torch.Tensor, int]: Audio tensor and label
        """
        row = self.metadata.iloc[idx]
        use_orig_audio = random.random() < self.use_orig_audio_prob
        try:
            if self.apply_codec and not use_orig_audio:
                audio_format = row["audio_path"].split(".")[-1]
                try:
                    audio, sr = self.codec_applier(
                        row["audio_path"],
                        audio_format if audio_format not in ["opus", "flac"] else None
                        )
                except Exception as e:
                    logging.error(f"Error loading audio file {row['audio_path']}: {e}. Falling back to no_law codec.")
                    try:
                        audio, sr = self.codec_applier(
                            row["audio_path"],
                            audio_format if audio_format not in ["opus", "flac"] else None,
                            no_law=True
                        )
                    except Exception as e:
                        logging.error("Fallinng back to torchaudio.load")
                        audio, sr = load_audio(row["audio_path"])
            else:
                audio, sr = load_audio(row["audio_path"])
        except Exception as e:
            logging.error(f"Error loading audio file {row['audio_path']}: {e}. Skipping sample.")
            return self.__getitem__((idx + 1) % len(self))

        if audio.ndim < 2:
            audio = audio.unsqueeze(0)
        if audio.shape[0] > 1:
            audio = audio.mean(dim=0)

        if sr != self.sr:
            resampler = torchaudio.transforms.Resample(sr, self.sr)
            audio = resampler(audio)
        audio = torchaudio.functional.preemphasis(audio)

        if self.apply_augs and not use_orig_audio:
            audio = self.augmentor(audio, self.sr)

        audio = pad_random(audio, self.max_audio_length)

        label = format_label(row["label"])
        if label is None:
            logging.error(f"Invalid label: {row['label']}. Skipping sample.")
            return self.__getitem__((idx + 1) % len(self))

        return audio, label

    def create_annots(self, *args, **kwargs) -> pd.DataFrame:
        """
        Create annotations DataFrame for the dataset.
        Must be implemented by subclasses.

        Returns:
            pd.DataFrame: DataFrame with audio_path and label columns
        """
        raise NotImplementedError("Subclasses must implement create_annots method")

    def save_metadata(self, filename: str) -> None:
        """
        Save metadata to a CSV file.

        Args:
            filename (str): Name of the file (without extension)
        """
        if self.metadata is not None:
            os.makedirs(METADATA_ROOT, exist_ok=True)
            self.metadata.to_csv(os.path.join(METADATA_ROOT, f"{filename}.csv"), sep=",", index=False)


class FusedTrainDataset(Dataset):
    """
    Dataset that combines multiple datasets into one.

    Args:
        datasets (List[Dataset]): List of datasets to combine
    """
    def __init__(
        self,
        datasets: List[Any],
        apply_codec: bool = False,
        apply_augs: bool = False,
        codec_prob: Optional[float] = None,
        aug_cfg: Optional[Dict] = None,
        max_audio_length: int = 64600,
        sr: int = 16000,
        use_orig_audio_prob: float = 0.3,
    ):
        if not datasets:
            raise ValueError("FusedTrainDataset received empty datasets list")

        self.metadata = concatenate_datasets(datasets)
        self.max_audio_length = max_audio_length
        self.sr = sr
        self.apply_codec = apply_codec
        self.apply_augs = apply_augs
        self.use_orig_audio_prob = use_orig_audio_prob

        if self.apply_codec:
            self.codec_applier = Codecs(p=codec_prob)

        if self.apply_augs:
            self.augmentor = Augmentor(aug_cfg, RawBoostCfg)

    def __len__(self) -> int:
        """Return the total length of all datasets combined."""
        return len(self.metadata)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get an item from the appropriate dataset based on index.

        Args:
            idx (int): Global index into the combined dataset

        Returns:
            Tuple[torch.Tensor, int]: Audio tensor and label
        """
        row = self.metadata[idx]
        use_orig_audio = random.random() < self.use_orig_audio_prob

        row_apply_codec = bool(row.get("apply_codec", self.apply_codec))
        row_apply_augs = bool(row.get("apply_augs", self.apply_augs))

        try:
            if row_apply_codec and not use_orig_audio:
                audio_format = row["audio_path"].split(".")[-1]
                try:
                    audio, sr = self.codec_applier(
                        row["audio_path"],
                        audio_format if audio_format not in ["opus", "flac"] else None
                    )
                except Exception as e:
                    logging.error(f"Error loading audio file {row['audio_path']}: {e}. Falling back to no_law codec.")
                    try:
                        audio, sr = self.codec_applier(
                            row["audio_path"],
                            audio_format if audio_format not in ["opus", "flac"] else None,
                            no_law=True
                        )
                    except Exception:
                        logging.error("Falling back to torchaudio.load")
                        audio, sr = load_audio(row["audio_path"])
            else:
                audio, sr = load_audio(row["audio_path"])

            if audio.ndim < 2:
                audio = audio.unsqueeze(0)
            if audio.shape[0] > 1:
                audio = audio.mean(dim=0)

            if sr != self.sr:
                resampler = torchaudio.transforms.Resample(sr, self.sr)
                audio = resampler(audio)
                del resampler
            audio = torchaudio.functional.preemphasis(audio)

            if row_apply_augs and not use_orig_audio:
                audio = self.augmentor(audio, self.sr)

            audio = pad_random(audio, self.max_audio_length)

            label = format_label(row["label"])
            if label is None:
                logging.error(f"Invalid label: {row['label']}. Skipping sample.")
                return self.__getitem__((idx + 1) % len(self))
        except Exception as e:
            logging.error(f"Error applying augmentations to audio file {row['audio_path']}: {e}. Skipping sample.")
            return self.__getitem__((idx + 1) % len(self))

        return audio, label
