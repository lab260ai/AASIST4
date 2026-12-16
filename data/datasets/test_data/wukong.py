import os
import pandas as pd
from data.datasets.base import BaseTrainDataset
from data.datasets.registry import register_dataset


class WuKongDataset(BaseTrainDataset):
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

        self.metadata = self.create_annots(root_dir, save_annot, annot)

    def create_annots(self, root_dir, save=False, annot=None):
        if annot is not None and os.path.exists(annot):
            return pd.read_csv(annot)

        key_csv_dirs = []
        for current_dir, dirs, files in os.walk(root_dir):
            if "key.csv" in files:
                key_csv_dirs.append(os.path.abspath(current_dir))

        res = []
        for p in key_csv_dirs:
            m_p = os.path.join(p, "key.csv")
            m = pd.read_csv(m_p)
            for idx, item in m.iterrows():
                res.append(
                    {
                        "audio_path": os.path.join(p, item["audio_file"]),
                        "label": 1 if item["fake"] == "F" else 0
                    }
                )


        df = pd.DataFrame(res)
        if save and annot is not None:
            os.makedirs(os.path.dirname(annot), exist_ok=True)
            df.to_csv(annot, sep=",", index=False)
        return df


register_dataset("WuKong", WuKongDataset)
