"""
Dataset mixin classes.
"""
import os
import pandas as pd


class ASVspoofDatasetMixin:
    """
    Mixin class with common functionality for ASVspoof datasets.
    """
    def _parse_protocol_file(self, trials_path, audio_col_idx, label_col_idx, file_ext=".flac"):
        """
        Parse ASVspoof protocol file format.

        Args:
            trials_path (str): Path to protocol file
            audio_col_idx (int): Index of the column containing audio file names
            label_col_idx (int): Index of the column containing labels
            file_ext (str): File extension to append to audio file names

        Returns:
            tuple: Lists of audio files and labels
        """
        with open(trials_path, 'r') as f:
            lines = f.readlines()

        # Check if file is empty
        if not lines:
            raise ValueError(f"Protocol file is empty: {trials_path}")

        data = [line.strip().split() for line in lines]
        audio_files = [row[audio_col_idx] for row in data]
        labels = [row[label_col_idx] for row in data]

        return audio_files, labels

    def _create_annots_from_protocol(self, flac_dir, trials_path, audio_col_idx, label_col_idx, label_map=None, file_ext=".flac", save=False, annot=None):
        """
        Create annotations from a protocol file.

        Args:
            flac_dir (str): Directory containing audio files
            trials_path (str): Path to protocol file
            audio_col_idx (int): Index of the column containing audio file names
            label_col_idx (int): Index of the column containing labels
            label_map (Optional[dict]): Mapping for label values
            file_ext (str): File extension to append to audio file names
            save (bool): Whether to save annotations to disk
            annot (Optional[str]): Path to pre-existing annotation file

        Returns:
            pd.DataFrame: DataFrame with audio_path and label columns
        """
        if annot is not None and os.path.exists(annot):
            return pd.read_csv(annot)

        try:
            with open(trials_path, 'r') as f:
                lines = f.readlines()
        except FileNotFoundError:
            print(f"Error: File not found at {trials_path}")
            return None
        except Exception as e:
            print(f"An error occurred while reading the file: {e}")
            return None

        # Check if file is empty
        if not lines:
            print("Error: File is empty")
            return None

        data = [line.strip().split() for line in lines]
        audio_files = [row[audio_col_idx] for row in data]
        labels = [row[label_col_idx] for row in data]

        if label_map is not None:
            labels = [label_map.get(label, label) for label in labels]

        # Prepend root_dir to audio paths
        audio_paths = [os.path.join(flac_dir, audio_file + file_ext) for audio_file in audio_files]

        df = pd.DataFrame({'audio_path': audio_paths, 'label': labels})
        if save and annot is not None:
            os.makedirs(os.path.dirname(annot), exist_ok=True)
            df.to_csv(annot, sep=",", index=False)
        return df


class ADDDatasetMixin:
    """
    Mixin class with common functionality for ADD datasets.
    """
    def _parse_protocol_file(self, trials_path, audio_col_idx, label_col_idx, file_ext=".wav"):
        """Parse ADD protocol file format."""
        with open(trials_path, 'r') as f:
            lines = f.readlines()

        if not lines:
            raise ValueError(f"Protocol file is empty: {trials_path}")

        data = [line.strip().split() for line in lines]
        audio_files = [row[audio_col_idx] for row in data]
        labels = [row[label_col_idx] for row in data]

        return audio_files, labels

    def _create_annots_from_protocol(self, flac_dir, trials_path, save=False, annot=None, subdir=None):
        if annot is not None and os.path.exists(annot):
            return pd.read_csv(annot)
        try:
            with open(trials_path, 'r') as f:
                lines = f.readlines()
        except FileNotFoundError:
            print(f"Error: File not found at {trials_path}")
            return None
        except Exception as e:
            print(f"An error occurred while reading the file: {e}")
            return None
        if not lines:
            print("Error: File is empty")
            return None
        data = [line.strip().split() for line in lines]
        first_col = [row[0] for row in data]
        last_col = [0 if row[1] == "fake" else 1 for row in data]
        if subdir is not None:
            audio_paths = [os.path.join(flac_dir, subdir, audio_file) for audio_file in first_col]
        else:
            audio_paths = [os.path.join(flac_dir, audio_file) for audio_file in first_col]
        df = pd.DataFrame({'audio_path': audio_paths, 'label': last_col})
        if save and annot is not None:
            os.makedirs(os.path.dirname(annot), exist_ok=True)
            df.to_csv(annot, sep=",", index=False)
        return df
