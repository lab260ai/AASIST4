from data.datasets.base import BaseTrainDataset
from data.datasets.registry import register_dataset
from utils import get_all_file_paths
import os
import pandas as pd
import json

class EmoFake(BaseTrainDataset):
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
        self.metadata = self.create_annots(root_dir, meta_path, save_annot, annot)

    def create_annots(self, root_dir, meta_path, save_annot, annot=None):
        if annot is not None and os.path.exists(annot):
            return pd.read_csv(annot)

        with open(meta_path, 'r') as f:
            data = [line.strip().split() for line in f.readlines()]

        audio_paths = [os.path.join(root_dir, x[0]) for x in data]
        labels = [0 if x[1] == "spoof" else 1 for x in data]

        df = pd.DataFrame({'audio_path': audio_paths, 'label': labels})
        if save_annot and annot is not None:
            os.makedirs(os.path.dirname(annot), exist_ok=True)
            df.to_csv(annot, sep=",", index=False)
        return df


register_dataset("emofake_train", EmoFake)
register_dataset("emofake_dev", EmoFake)
register_dataset("emofake_test", EmoFake)
