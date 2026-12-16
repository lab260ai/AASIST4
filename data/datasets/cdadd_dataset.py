"""
CDADD dataset.
"""
import os
import pandas as pd
from data.datasets.base import BaseTrainDataset
from data.datasets.registry import register_dataset
from utils import get_all_file_paths


class CDADD(BaseTrainDataset):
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

        self.metadata = self.create_annots(root_dir, save_annot, annot, subset)

    def create_annots(self, root_dir, save=False, annot=None, subset=None):
        if annot is not None and os.path.exists(annot):
            return pd.read_csv(annot)

        wavs = os.path.join(root_dir)
        audios = get_all_file_paths(wavs, ".wav")

        if "dev" in root_dir:
            audios += get_all_file_paths(os.path.join("/".join(root_dir.split("/")[:-1]), "dataset_LibriTTS/dev-clean"), ".wav")

        real_audios = [x for x in audios if "real" in x]
        fake_audios = [x for x in audios if "real" not in x]

        df = pd.DataFrame({"audio_path": real_audios + fake_audios, "label": [1] * len(real_audios) + [0] * len(fake_audios)})

        if save and annot is not None:
            os.makedirs(os.path.dirname(annot), exist_ok=True)
            df.to_csv(annot, sep=",", index=False)
        return df


register_dataset("cdadd_train", CDADD)
register_dataset("cdadd_dev", CDADD)
