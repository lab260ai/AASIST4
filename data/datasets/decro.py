"""
DeepVoice dataset.
"""
import os
import pandas as pd
from data.datasets.base import BaseTrainDataset
from data.datasets.registry import register_dataset
from utils import get_all_file_paths


class DECRO(BaseTrainDataset):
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

        self.metadata = self.create_annots(root_dir, meta_path, save_annot, annot)

    def create_annots(self, root_dir, meta_path, save=False, annot=None):
        if annot is not None and os.path.exists(annot):
            return pd.read_csv(annot)
        all_wavs = []
        for filename in os.listdir(root_dir):
            if filename.endswith(".txt"):
                df = pd.read_csv(os.path.join(root_dir, filename), sep=" ", names=["_", "audio_path", "__", "___", "label"])
                for index, row in df.iterrows():
                    all_wavs.append(
                        {"audio_path": os.path.join(root_dir, filename.replace(".txt", ""), row["audio_path"] + ".wav"), "label": 0 if row["label"] == "spoof" else 1}
                    )
        df = pd.DataFrame(all_wavs)

        if save and annot is not None:
            os.path.dirname(annot) and os.path.exists(os.path.dirname(annot)) or os.makedirs(os.path.dirname(annot), exist_ok=True)
            df.to_csv(annot, sep=",", index=False)
        return df


register_dataset("decro_train", DECRO)
