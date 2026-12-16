"""
ShiftySpeech dataset.
"""
import os
import pandas as pd
from .base import BaseTrainDataset
from .registry import register_dataset
from utils import get_all_file_paths


class ShiftySpeech(BaseTrainDataset):
    def __init__(self,
                 root_dir=None,
                 meta_path=None,
                 subset="train",
                 apply_codec=False,
                 apply_augs=False,
                 save_annot=False,
                 annot=None,
                 codec_prob=None,
                 aug_cfg=None,
                 max_audio_lenght=64400,

                                  use_orig_audio_prob=0.3):

        super().__init__(apply_codec=apply_codec,
                         apply_augs=False,
                         annot=annot,
                         codec_prob=codec_prob,
                         aug_cfg=aug_cfg,
                         max_audio_length=max_audio_lenght,
                                                  use_orig_audio_prob=use_orig_audio_prob)

        self.metadata = self.create_annots(root_dir, save_annot, annot)

    def create_annots(self, root_dir, save=False, annot=None):
        if annot is not None and os.path.exists(annot):
            return pd.read_csv(annot)

        root_dir = os.path.join(root_dir, "ShiftySpeech")
        tts_wavs_path = os.path.join(root_dir, "TTS")
        vocoder_wavs_path = os.path.join(root_dir, "Vocoders")
        real_wavs = os.path.join(root_dir, "real-data")

        tts_wavs_paths = get_all_file_paths(tts_wavs_path, ".flac")
        vocoder_wavs_paths = get_all_file_paths(vocoder_wavs_path, ".flac")
        real_wavs_paths = get_all_file_paths(real_wavs, ".wav")

        audios = real_wavs_paths + tts_wavs_paths + vocoder_wavs_paths
        labels = [1] * len(real_wavs_paths) + [0] * (len(tts_wavs_paths) + len(vocoder_wavs_paths))

        df = pd.DataFrame({
            "audio_path": audios,
            "label": labels
            })

        if save and annot is not None:
            os.makedirs(os.path.dirname(annot), exist_ok=True)
            df.to_csv(annot, sep=",", index=False)
        return df


register_dataset("shiftyspeech_train", ShiftySpeech)
