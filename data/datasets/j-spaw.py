"""
FoR dataset.
"""
import os
import pandas as pd
from data.datasets.base import BaseTrainDataset
from data.datasets.registry import register_dataset
from utils import get_all_file_paths


class JSpaw(BaseTrainDataset):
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

        self.subset = subset
        self.metadata = self.create_annots(root_dir, meta_path, save_annot, annot)

    def create_annots(self, root_dir, meta_path, save_annot, annot=None):
        if annot is not None and os.path.exists(annot):
            return pd.read_csv(annot)


        df1 = pd.read_csv(os.path.join(root_dir, "metadata_LA.txt"), names=["_", "audio_path", "__", "___", "____", "label", "_____", "______"], sep=" ")

        asv_path = os.path.join(root_dir, "wav", "ASV")
        df2 = pd.DataFrame({"audio_path": get_all_file_paths(asv_path, [".wav", ".mp3", ".flac"]), "label": 1})

        df1["audio_path"] = df1["audio_path"].apply(lambda x: os.path.join(root_dir, "wav", "LA", x + ".wav") if os.path.exists(os.path.join(root_dir, "wav", "LA", x + ".wav")) else os.path.join(root_dir, "wav", "ASV", x + ".wav"))

        df1 = df1[["audio_path", "label"]]
        df2 = df2[["audio_path", "label"]]

        df = pd.concat([df1, df2])

        df["label"] = df["label"].apply(lambda x: 0 if x == "spoof" else 1)

        if save_annot and annot is not None:
            os.makedirs(os.path.dirname(annot), exist_ok=True)
            df.to_csv(annot, sep=",", index=False)
        return df


register_dataset("j-spaw_train", JSpaw)
