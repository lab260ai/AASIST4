"""
DFAAD dataset.
"""
import os
import pandas as pd
from data.datasets.base import BaseTrainDataset
from data.datasets.registry import register_dataset
from utils import get_all_file_paths


class DFAAD(BaseTrainDataset):
    def __init__(self,
                 root_dir=None,
                 meta_path=None,
                 name="train",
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
                         apply_augs=apply_augs,
                         annot=annot,
                         codec_prob=codec_prob,
                         aug_cfg=aug_cfg,
                         max_audio_length=max_audio_lenght,
                                                  use_orig_audio_prob=use_orig_audio_prob)

        self.subset = name
        self.metadata = self.create_annots(root_dir, save_annot, annot)

    def create_annots(self, flac_dir, save=False, annot=None):
        if annot is not None and os.path.exists(annot):
            return pd.read_csv(annot)

        all_audios = get_all_file_paths(flac_dir, [".flac", ".wav"])
        if self.subset == "train":
            all_audios = [x for x in all_audios if "test" not in x]
        else:
            all_audios = [x for x in all_audios if "test" in x]

        df = pd.DataFrame({"audio_path": all_audios, "label": [1 if "DATASET_VCTK_BONAFIDE" in x else 0 for x in all_audios]})

        if save and annot is not None:
            os.makedirs(os.path.dirname(annot), exist_ok=True)
            df.to_csv(annot, sep=",", index=False)
        return df


register_dataset("dfaad_train", DFAAD)
register_dataset("dfaad_test", DFAAD)
