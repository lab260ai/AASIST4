from data.datasets.base import BaseTrainDataset
from data.datasets.registry import register_dataset
import os
import pandas as pd
from utils import get_all_file_paths


class DDSD(BaseTrainDataset):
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
        self.metadata = self.create_annots(root_dir, save_annot, annot)

    def create_annots(self, root_dir, save_annot, annot=None):
        if annot is not None and os.path.exists(annot):
            return pd.read_csv(annot)

        proto_dir = os.path.join(root_dir, "metadata/protocols")
        all_wavs = []
        for filename in os.listdir(proto_dir):
            if filename.endswith(".txt"):
                df = pd.read_csv(os.path.join(proto_dir, filename), sep="|")
                df = df[["FILE_PATH", "TYPE"]]
                for index, row in df.iterrows():
                    if os.path.exists(os.path.join(root_dir, row["FILE_PATH"])):
                        all_wavs.append(
                            {"audio_path": os.path.join(root_dir, row["FILE_PATH"]), "label": 0 if row["TYPE"] == "spoof" else 1}
                        )
        df = pd.DataFrame(all_wavs)
        if save_annot and annot is not None:
            os.makedirs(os.path.dirname(annot), exist_ok=True)
            df.to_csv(annot, sep=",", index=False)
        return df


register_dataset("ddsd_train", DDSD)
