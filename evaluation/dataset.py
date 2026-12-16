from torch.utils.data import Dataset
import torch
from torchaudio.transforms import Resample
import torchaudio
import pandas as pd
from utils import load_audio, pad_random, format_label
from data.codec_utils import Codecs
from data.augmentations import Augmentor
from data.rawboost import RawBoostCfg


def load_eval_datasets(cfg):
    all_datasets = {}
    path_mappings = {}  # dataset_name -> {index: path}
    for name, ds_cfg in cfg["datasets"].items():
        dataset = EvalDataset(ds_cfg["annot_path"], cfg)
        all_datasets[name] = dataset
        # Create path mapping: index -> path
        path_mappings[name] = {
            idx: path for idx, path in enumerate(dataset.ds["audio_path"].tolist())
        }
    return all_datasets, path_mappings


class EvalDataset(Dataset):
    def __init__(self, annot_path, config, *args, **kwargs):
        self.ds = pd.read_csv(annot_path)
        self.cfg = config
        self.sr = self.cfg["sr"]
        if self.cfg["use_tta"]:
            self.codec = Codecs(self.cfg["tta"]["codec_prob"])
            self.augment = Augmentor(self.cfg["tta"]["aug_cfg"], RawBoostCfg)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        sample = self.ds.iloc[idx]

        label = format_label(sample["label"])
        audio_path = sample["audio_path"]

        if not self.cfg["window_slicing"] and self.cfg["use_tta"]:
            audios_tta = []
            for i in range(self.cfg["tta_steps"]):
                audio_tta, sr = self.codec(audio_path, audio_path.split(".")[-1])
                if sr != self.sr:
                    resampler = torchaudio.transforms.Resample(sr, self.sr)
                    audio_tta = resampler(audio_tta)

                audio_tta = torchaudio.functional.preemphasis(audio_tta)
                audio_tta = self.augment(audio_tta, self.sr)
                audio_tta = pad_random(audio_tta, self.cfg["window_size"])
                audios_tta.append(audio_tta)
            # Return index instead of path for easier gathering
            return torch.stack(audios_tta), label, idx

        # torchaudio.load handles spaces correctly without shell escaping
        try:
            audio, sr = load_audio(audio_path)
        except Exception as e:
            print(f"Error loading {audio_path}: {e}")
            # Return dummy silence
            audio = torch.zeros(1, self.cfg["sr"])
            sr = self.cfg["sr"]

        if audio.numel() == 0:
            print(f"Warning: Empty audio file found: {audio_path}")
            # Create dummy silence to avoid crashes
            audio = torch.zeros(1, self.cfg["sr"])
            sr = self.cfg["sr"]

        if audio.shape[0] > 1:
            # Convert multi-channel audio to mono but keep channel dim for preemphasis/resample
            audio = audio.mean(dim=0, keepdim=True)

        if self.cfg["sr"] != sr:
            resampler = Resample(sr, self.cfg["sr"])
            audio = resampler(audio)
        audio = torchaudio.functional.preemphasis(audio)

        # Work with 1D torch tensor for consistent padding/cropping behavior.
        if audio.ndim > 1:
            audio = audio.squeeze(0)  # (1, T) -> (T,)

        if audio.numel() > self.cfg["window_size"] and self.cfg.get("window_slicing", False):
            # Deterministic window slicing over the full waveform.
            # Shape: (num_windows, window_size)
            stride = int(self.cfg["window_size"] - self.cfg["hop_length"])
            if stride <= 0:
                raise ValueError(
                    f"Invalid hop_length/window_size: hop_length={self.cfg['hop_length']} "
                    f"must be < window_size={self.cfg['window_size']}."
                )
            X_pad = audio.unfold(0, int(self.cfg["window_size"]), stride)
            # Ensure at least one window (should hold due to condition), but keep safe:
            if X_pad.numel() == 0:
                X_pad = pad_random(audio, int(self.cfg["window_size"])).unsqueeze(0)
        else:
            X_pad = pad_random(audio, int(self.cfg["window_size"]))

        # Return index instead of path for easier gathering
        return X_pad, label, idx
