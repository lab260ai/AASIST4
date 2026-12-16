"""
ASVspoof 2019 eval/dev dataset.
"""
from data.datasets.base import BaseTrainDataset
from data.datasets.mixins import ASVspoofDatasetMixin
from data.datasets.registry import register_dataset


class ASVspoof2019DatasetEval(BaseTrainDataset, ASVspoofDatasetMixin):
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

        self.metadata = self.create_annots(root_dir, meta_path, save_annot, annot)

    def create_annots(self, flac_dir, trials_path, save=False, annot=None):
        return self._create_annots_from_protocol(flac_dir, trials_path, audio_col_idx=1, label_col_idx=4, file_ext=".flac", save=save, annot=annot)


register_dataset("asvspoof2019_dev", ASVspoof2019DatasetEval)
