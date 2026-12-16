import os
from abc import ABC, abstractmethod
from typing import Dict, List, Union
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm


class AudioFileDataset(Dataset):
    """Dataset for loading audio files for evaluation."""
    
    def __init__(self, audio_files, preprocess_fn):
        self.audio_files = audio_files
        self.preprocess_fn = preprocess_fn
    
    def __len__(self):
        return len(self.audio_files)
    
    def __getitem__(self, idx):
        file_path = self.audio_files[idx]
        # try:
        audio = self.preprocess_fn(file_path)
        return file_path, audio, True  # (file_path, audio_data, success)
        # except Exception as e:
        #     return file_path, None, str(e)  # (file_path, None, error_message)


def audio_collate_fn(batch):
    """Custom collate function for audio dataset."""
    file_paths = []
    audios = []
    successes = []
    
    for file_path, audio, success in batch:
        file_paths.append(file_path)
        audios.append(audio)
        successes.append(success)
    
    return file_paths, audios, successes


class AntispoofingWrapper(ABC):

    def __init__(self, device='cuda'):
        self.device = device
        self.model = None
    
    @abstractmethod
    def load_model(self, model_path: str, **kwargs):
        pass
    
    @abstractmethod
    def preprocess_audio(self, audio_path: str) -> np.ndarray:
        pass
    
    @abstractmethod
    def predict_batch(self, audio_batch: Union[np.ndarray, List[np.ndarray]]) -> np.ndarray:
        pass
    
    def evaluate(self, input_path: str, batch_size: int = 8, extensions: tuple = ('.wav', '.flac', '.mp3')) -> Dict[str, float]:
        if not os.path.isdir(input_path):
            raise ValueError(f"Input path {input_path} is not a valid directory")
        
        # Collect all audio files
        audio_files = []
        for root, _, files in os.walk(input_path):
            for file in files:
                if file.lower().endswith(extensions):
                    audio_files.append(os.path.join(root, file))
        
        if len(audio_files) == 0:
            raise ValueError(f"No audio files found in {input_path}")
        
        print(f"Found {len(audio_files)} audio files")
        
        # Create dataset and dataloader
        dataset = AudioFileDataset(audio_files, self.preprocess_audio)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=16,
            pin_memory=False,  # Audio preprocessing might not benefit from pin_memory
            collate_fn=audio_collate_fn,
            shuffle=False
        )
        
        results = {}
        error_count = 0
        
        # Process batches with tqdm progress bar
        for file_paths, audios, successes in tqdm(dataloader, desc="Processing audio files"):
            batch_audio = []
            valid_files = []
            
            # Filter out failed preprocessing attempts
            for file_path, audio, success in zip(file_paths, audios, successes):
                if success is True and audio is not None:
                    # Convert to numpy if it's a tensor
                    if isinstance(audio, torch.Tensor):
                        audio = audio.numpy()
                    batch_audio.append(audio)
                    valid_files.append(file_path)
                else:
                    error_count += 1
                    if isinstance(success, str):  # success contains error message
                        print(f"Error processing {file_path}: {success}")
            
            # Skip empty batches
            if len(batch_audio) == 0:
                continue
            
            # Run inference on valid batch
            try:
                scores = self.predict_batch(batch_audio)
                for file_path, score in zip(valid_files, scores):
                    results[file_path] = float(score)
            except Exception as e:
                print(f"Error during batch inference: {e}")
                error_count += len(valid_files)
                continue
        
        if error_count > 0:
            print(f"Warning: {error_count} files failed to process")
        
        return results
    
    def evaluate_single(self, audio_path: str) -> float:
        """
        Evaluate a single audio file.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Prediction score
        """
        audio = self.preprocess_audio(audio_path)
        score = self.predict_batch([audio])
        if hasattr(score, 'ndim') and score.ndim == 0:
            return float(score)
        return float(score[0])

