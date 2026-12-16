import os
import sys
import torch
import torchaudio
import torch.nn.functional as F
import numpy as np
from typing import List, Union
from pathlib import Path

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from antispoofing_wrapper import AntispoofingWrapper


class Res2TCNGuardWrapper(AntispoofingWrapper):
    """
    Wrapper for Res2TCNGuard model (Res2Net + TCN for audio deepfake detection)
    
    The model expects:
    - Sample rate: 16kHz
    - Audio length: 64600 samples (~4 seconds)
    - Input: raw waveform
    - Output: 0 = real (bonafide), 1 = fake (spoof)
    """
    
    def __init__(self, device='cuda'):
        super().__init__(device)
        self.target_sr = 16000
        self.max_samples = 64600
        
    def load_model(self, model_path: str = None, **kwargs):
        """
        Load Res2TCNGuard model.
        
        Args:
            model_path: Path to model weights file. If None, uses default path.
            **kwargs: Additional arguments (not used)
        """
        # Import model classes
        try:
            import importlib.util
            current_dir = os.path.dirname(os.path.abspath(__file__))
            spec = importlib.util.spec_from_file_location(
                "res2tcn_model", 
                os.path.join(current_dir, "res2tcn.py")
            )
            res2tcn_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(res2tcn_module)
            
            TestModel = res2tcn_module.TestModel
        except Exception as e:
            raise ImportError(f"Failed to import Res2TCNGuard model: {e}")
        
        # Set default model path if not provided
        if model_path is None:
            current_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(current_dir, "best_1.495.pth")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model weights not found at {model_path}")
        
        print(f"Loading Res2TCNGuard model from {model_path}...")
        
        # Initialize model
        self.model = TestModel()
        
        # Load weights
        state_dict = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()
        
        print("Res2TCNGuard model loaded successfully!")
        
    def preprocess_audio(self, audio_path: str) -> np.ndarray:
        """
        Load and preprocess audio file for Res2TCNGuard model.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Preprocessed audio as numpy array
        """
        # Load audio
        waveform, sr = torchaudio.load(audio_path)
        
        # Convert to mono if stereo
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        # Resample if needed
        if sr != self.target_sr:
            resampler = torchaudio.transforms.Resample(sr, self.target_sr)
            waveform = resampler(waveform)
        
        # Trim or pad to max_samples
        if waveform.shape[1] > self.max_samples:
            waveform = waveform[:, :self.max_samples]
        elif waveform.shape[1] < self.max_samples:
            pad_length = self.max_samples - waveform.shape[1]
            waveform = F.pad(waveform, (0, pad_length))
        
        # Remove channel dimension
        return waveform.squeeze(0).numpy()
    
    def predict_batch(self, audio_batch: Union[np.ndarray, List[np.ndarray]]) -> np.ndarray:
        """
        Predict scores for a batch of audio samples.
        
        Args:
            audio_batch: List of preprocessed audio arrays or a single batch array
            
        Returns:
            Array of prediction scores (probability of being spoof/fake)
        """
        # Convert list of arrays to batch tensor
        if isinstance(audio_batch, list):
            batch_tensor = torch.stack([torch.from_numpy(audio) for audio in audio_batch])
        else:
            batch_tensor = torch.from_numpy(audio_batch)
        
        # Ensure batch dimension exists
        if batch_tensor.dim() == 1:
            batch_tensor = batch_tensor.unsqueeze(0)
        
        batch_tensor = batch_tensor.to(self.device)
        
        # Run inference
        with torch.no_grad():
            output = self.model(batch_tensor)
            fake_scores = output[:, 1].cpu().numpy()
        
        return fake_scores


