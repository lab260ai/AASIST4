"""
LibriVoc dataset.
"""
import os
import pandas as pd
from data.datasets.base import BaseTrainDataset
from data.datasets.registry import register_dataset
from utils import get_all_file_paths


class LibriVocDataset(BaseTrainDataset):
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

    def create_annots(self, flac_dir, meta_path, save=False, annot=None):
        if annot is not None and os.path.exists(annot):
            return pd.read_csv(annot)

        all_audio_paths = get_all_file_paths(flac_dir, ".wav")
        meta = pd.read_csv(meta_path, names=["audio_name"])
        all_audio_names = set(meta["audio_name"])

        results = []
        for wav in all_audio_paths:
            if os.path.basename(wav).replace("_gen", "") in all_audio_names:
                results.append([wav, int(not("gen" in wav))])

        df = pd.DataFrame(results, columns=["audio_path", "label"])

        if save and annot is not None:
            os.path.dirname(annot) and os.path.exists(os.path.dirname(annot)) or os.makedirs(os.path.dirname(annot), exist_ok=True)
            df.to_csv(annot, sep=",", index=False)
        return df


register_dataset("librivoc_train", LibriVocDataset)
register_dataset("librivoc_dev", LibriVocDataset)
register_dataset("librivoc_test", LibriVocDataset)
