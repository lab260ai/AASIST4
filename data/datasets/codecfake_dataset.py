"""
CodecFake datasets.
"""
import os
import pandas as pd
from data.datasets.base import BaseTrainDataset
from data.datasets.registry import register_dataset


class CodecFake(BaseTrainDataset):
    def __init__(self,
                 root_dir=None,
                 meta_path=None,
                 subset="",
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

    def create_annots(self, flac_dir, save=False, annot=None):
        if annot is not None and os.path.exists(annot):
            return pd.read_csv(annot)

        subsets = [x.replace(".txt", "") for x in os.listdir(os.path.join(flac_dir, 'label'))]
        audios = []
        labels = []
        for subset in subsets:
            original_subset = subset  # Keep track of original subset name for filtering
            with open(os.path.join(flac_dir, 'label', f"{subset}.txt"), 'r') as f:
                lines = f.readlines()
                print(len(lines))

            if subset == "A3":
                subset = "A3_fake"
            if subset not in ["train", "dev"]:
                subset = os.path.join("test", subset)

            data = [line.strip().split() for line in lines]
            first_col = [row[0] for row in data]
            last_col = [0 if row[1] == "fake" else 1 for row in data]

            # Filter out A3 samples with "real" label
            audio_paths = []
            filtered_labels = []
            for audio_file, label in zip(first_col, last_col):
                # Skip if subset contains "A3" and label is "real" (1)
                if "A3" in original_subset and label == 1:
                    continue
                audio_paths.append(os.path.join(flac_dir, subset, audio_file))
                filtered_labels.append(label)

            audios.extend(audio_paths)
            labels.extend(filtered_labels)

        df = pd.DataFrame({'audio_path': audios, 'label': labels})

        if save and annot is not None:
            os.makedirs(os.path.dirname(annot), exist_ok=True)
            df.to_csv(annot, sep=",", index=False)
        return df

register_dataset("codecfake_train", CodecFake)
