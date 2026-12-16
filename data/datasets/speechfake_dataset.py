"""
SpeechFake dataset.
"""
import os
import pandas as pd
from data.datasets.base import BaseTrainDataset
from data.datasets.registry import register_dataset
from utils import get_all_file_paths


class SpeechFake(BaseTrainDataset):
    """SpeechFake dataset."""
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

        fake_wavs_BD = os.path.join(root_dir, "BD_new")
        fake_wavs_MD = os.path.join(root_dir, "MD_new")
        real_wavs = os.path.join(root_dir, "Real")

        fake_audios = get_all_file_paths(fake_wavs_BD, ".wav") + get_all_file_paths(fake_wavs_MD, ".wav")
        real_audios = get_all_file_paths(real_wavs, ".wav")

        df = pd.DataFrame({
            "audio_path": fake_audios + real_audios,
            "label": [0] * len(fake_audios) + [1] * len(real_audios)
            })

        if save and annot is not None:
            os.makedirs(os.path.dirname(annot), exist_ok=True)
            df.to_csv(annot, sep=",", index=False)
        return df


register_dataset("speechfake_train", SpeechFake)
