"""
ADD 2022 dataset.
"""
from data.datasets.base import BaseTrainDataset
from data.datasets.mixins import ADDDatasetMixin
from data.datasets.registry import register_dataset
import os
import pandas as pd


class ADD2022(BaseTrainDataset):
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
                         apply_augs=apply_augs,
                         annot=annot,
                         codec_prob=codec_prob,
                         aug_cfg=aug_cfg,
                         max_audio_length=max_audio_lenght,
                         use_orig_audio_prob=use_orig_audio_prob)

        self.subset = subset
        self.metadata = self.create_annots(meta_path, root_dir, save_annot, annot)

    def create_annots(self, meta_path, root_dir, save=False, annot=None):
        if annot is not None and os.path.exists(annot):
            return pd.read_csv(annot)

        df = pd.read_csv(meta_path, sep=" ",
                 usecols=["audio_path", "label"],
                 names=["audio_path", "label"])

        df["audio_path"] = df["audio_path"].apply(lambda x: os.path.join(root_dir, x))
        df["label"] = df["label"].apply(lambda x: 0 if x == "fake" else 1)

        if save and annot is not None:
            os.makedirs(os.path.dirname(annot), exist_ok=True)
            df.to_csv(annot, sep=",", index=False)
        return df


register_dataset("add2022_train", ADD2022)
register_dataset("add2022_dev", ADD2022)
