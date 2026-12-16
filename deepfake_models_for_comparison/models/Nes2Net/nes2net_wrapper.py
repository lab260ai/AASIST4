"""
Nes2Net wrapper for anti-spoofing inference.
"""

# https://arxiv.org/pdf/2504.05657

import sys
import os
from typing import List, Union
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import librosa
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from antispoofing_wrapper import AntispoofingWrapper


def pad(x, max_len):
    """Pad audio to max_len by repeating."""
    x_len = x.shape[0]
    if x_len >= max_len:
        return x[:max_len]
    num_repeats = int(max_len / x_len) + 1
    padded_x = np.tile(x, (1, num_repeats))[:, :max_len][0]
    return padded_x


class AudioDataset(Dataset):
    """Dataset for loading and preprocessing audio files."""
    
    def __init__(self, audio_files: List[str], preprocess_fn):
        """
        Initialize dataset.
        
        Args:
            audio_files: List of paths to audio files
            preprocess_fn: Function to preprocess audio (takes file path, returns audio array)
        """
        self.audio_files = audio_files
        self.preprocess_fn = preprocess_fn
    
    def __len__(self):
        return len(self.audio_files)
    
    def __getitem__(self, idx):
        file_path = self.audio_files[idx]
        try:
            audio = self.preprocess_fn(file_path)
            return {'audio': audio, 'file_path': file_path, 'success': True}
        except Exception as e:
            return {'audio': None, 'file_path': file_path, 'success': False, 'error': str(e)}


def collate_fn(batch):
    """
    Collate function that filters out failed samples and handles batching.
    
    Args:
        batch: List of samples from dataset
        
    Returns:
        Dictionary with 'audio', 'file_paths', and 'valid_indices'
    """
    # Separate valid and failed samples
    valid_samples = []
    failed_samples = []
    
    for item in batch:
        if item['success']:
            valid_samples.append(item)
        else:
            failed_samples.append(item)
    
    # Log errors for failed files
    for item in failed_samples:
        error_msg = item.get('error', 'Unknown error')
        print(f"\nError processing {item['file_path']}: {error_msg}")
    
    if len(valid_samples) == 0:
        return {'audio': [], 'file_paths': [], 'valid_indices': []}
    
    audio_list = [item['audio'] for item in valid_samples]
    file_paths = [item['file_path'] for item in valid_samples]
    
    # Find max length in batch for padding
    max_len = max(audio.shape[0] for audio in audio_list)
    
    # Pad all audios to max length
    padded_audio = []
    for audio in audio_list:
        if audio.shape[0] < max_len:
            audio = pad(audio, max_len)
        padded_audio.append(audio)
    
    # Stack into batch tensor
    batch_tensor = torch.stack([torch.tensor(audio, dtype=torch.float32) for audio in padded_audio])
    
    return {
        'audio': batch_tensor,
        'file_paths': file_paths,
        'valid_indices': list(range(len(valid_samples)))
    }


class Nes2NetWrapper(AntispoofingWrapper):
    """
    Wrapper for Nes2Net anti-spoofing models.
    
    Supports three model variants:
    - WavLM_Nes2Net
    - WavLM_Nes2Net_X
    - WavLM_Nes2Net_X_SeLU
    """
    
    SUPPORTED_MODELS = ['WavLM_Nes2Net', 'WavLM_Nes2Net_X', 'WavLM_Nes2Net_X_SeLU']
    
    def __init__(self, model_name: str, device: str = 'cuda', 
                 test_mode: str = 'full', **model_kwargs):
        """
        Initialize Nes2Net wrapper.
        
        Args:
            model_name: Name of the model variant (see SUPPORTED_MODELS)
            device: Device to run inference on ('cuda' or 'cpu')
            test_mode: Either 'full' (use full audio) or '4s' (use first 4 seconds with padding)
            **model_kwargs: Additional model arguments (agg, dilation, pool_func, etc.)
        """
        super().__init__(device)
        
        if model_name not in self.SUPPORTED_MODELS:
            raise ValueError(f"Model {model_name} not supported. Choose from {self.SUPPORTED_MODELS}")
        
        self.model_name = model_name
        self.test_mode = test_mode
        self.model_kwargs = model_kwargs
        self.sample_rate = 16000
        self.max_len_4s = 64000  # 4 seconds at 16kHz
        
        # Set default model arguments
        self._set_default_args()
    
    def _set_default_args(self):
        """Set default arguments for model initialization."""
        defaults = {
            'agg': 'SEA',
            'dilation': 1,
            'pool_func': 'mean',
            'SE_ratio': [1],
            'Nes_ratio': [8, 8],
            'AASIST_scale': 32,
        }
        for key, value in defaults.items():
            if key not in self.model_kwargs:
                self.model_kwargs[key] = value
    
    def load_model(self, model_path: str, **kwargs):
        """
        Load Nes2Net model from checkpoint.
        
        Args:
            model_path: Path to model checkpoint (.pt file)
            **kwargs: Additional arguments (currently unused)
        """
        # Import the appropriate model class
        if self.model_name == 'WavLM_Nes2Net':
            from models.WavLM_Nes2Net import WavLM_Nes2Net_noRes as Model
        elif self.model_name == 'WavLM_Nes2Net_X':
            from models.WavLM_Nes2Net_X import WavLM_Nes2Net_noRes_w_allT as Model
        elif self.model_name == 'WavLM_Nes2Net_X_SeLU':
            from models.WavLM_Nes2Net_X_SeLU import WavLM_Nes2Net_SE_cat_SeLU as Model
        else:
            raise ValueError(f"Unknown model: {self.model_name}")
        
        # Create args object for model initialization
        class Args:
            pass
        args = Args()
        for key, value in self.model_kwargs.items():
            setattr(args, key, value)
        
        # Initialize model
        device_obj = torch.device(self.device)
        self.model = Model(args, device_obj).to(device_obj)
        
        # Load checkpoint
        print(f"Loading model from: {model_path}")
        saved_state_dict = torch.load(model_path, map_location=device_obj)
        model_state_dict = self.model.state_dict()
        filtered_state_dict = {k: v for k, v in saved_state_dict.items() if k in model_state_dict}
        model_state_dict.update(filtered_state_dict)
        self.model.load_state_dict(model_state_dict)
        
        self.model.eval()
        print("Model loaded successfully.")
    
    def preprocess_audio(self, audio_path: str) -> np.ndarray:
        """
        Load and preprocess a single audio file.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Preprocessed audio as numpy array
        """
        audio, _ = librosa.load(audio_path, sr=self.sample_rate, mono=True)
        
        if self.test_mode == '4s':
            audio = pad(audio, self.max_len_4s)
        
        return audio
    
    def predict_batch(self, audio_batch: Union[np.ndarray, List[np.ndarray]]) -> np.ndarray:
        """
        Run inference on a batch of audio samples.
        
        Args:
            audio_batch: List of preprocessed audio arrays
            
        Returns:
            Array of prediction scores
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        # Convert to tensors and stack
        if isinstance(audio_batch, list):
            # Find max length in batch
            max_len = max(audio.shape[0] for audio in audio_batch)
            
            # Pad all audios to max length
            padded_batch = []
            for audio in audio_batch:
                if audio.shape[0] < max_len:
                    audio = pad(audio, max_len)
                padded_batch.append(audio)
            
            # Stack into batch tensor
            batch_tensor = torch.stack([torch.tensor(audio, dtype=torch.float32) for audio in padded_batch])
        else:
            batch_tensor = torch.tensor(audio_batch, dtype=torch.float32)
        
        # Move to device
        batch_tensor = batch_tensor.to(self.device)
        
        # Run inference
        with torch.no_grad():
            predictions = self.model(batch_tensor)
        # print(predictions)
        
        # Convert to numpy
        if predictions.dim() > 1:
            predictions = predictions.squeeze()
        
        return predictions.cpu().numpy()
    
    def evaluate(self, input_path: str, batch_size: int = 8, 
                 extensions: tuple = ('.wav', '.flac', '.mp3'),
                 show_progress: bool = True) -> dict:
        """
        Evaluate all audio files in a directory with progress bar.
        
        Args:
            input_path: Path to directory containing audio files
            batch_size: Number of files to process in each batch
            extensions: Tuple of valid audio file extensions
            show_progress: Whether to show progress bar
            
        Returns:
            Dictionary mapping file paths to their prediction scores
        """
        if not os.path.isdir(input_path):
            raise ValueError(f"Input path {input_path} is not a valid directory")
        
        # Collect all audio files
        audio_files = []
        for root, _, files in os.walk(input_path):
            for file in sorted(files):
                if file.lower().endswith(extensions):
                    audio_files.append(os.path.join(root, file))
        
        if len(audio_files) == 0:
            raise ValueError(f"No audio files found in {input_path}")
        
        print(f"Found {len(audio_files)} audio files")
        print(f"Processing with batch size: {batch_size}")

        # Create dataset and dataloader
        dataset = AudioDataset(audio_files, self.preprocess_audio)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=20,  # Set to 0 to avoid multiprocessing issues with librosa
            pin_memory=False
        )

        # Process batches using DataLoader
        results = {}
        iterator = dataloader
        if show_progress:
            iterator = tqdm(dataloader, desc="Processing batches",
                            total=(len(audio_files) + batch_size - 1) // batch_size)

        for batch in iterator:
            # Skip empty batches
            if len(batch['file_paths']) == 0:
                continue
            
            # Run inference
            try:
                batch_audio = batch['audio'].to(self.device)
                
                with torch.no_grad():
                    predictions = self.model(batch_audio)
                
                # Convert to numpy
                if predictions.dim() > 1:
                    predictions = predictions.squeeze()
                scores = predictions.cpu().numpy()
                
                # Handle different score shapes
                if isinstance(scores, np.ndarray):
                    if scores.ndim == 0:
                        scores = [scores.item()]
                    else:
                        scores = scores.tolist() if scores.ndim == 1 else scores.flatten().tolist()
                
                # Store results
                for file_path, score in zip(batch['file_paths'], scores):
                    results[file_path] = float(score)
            except Exception as e:
                print(f"\nError during batch inference: {e}")
                continue
        
        return results

