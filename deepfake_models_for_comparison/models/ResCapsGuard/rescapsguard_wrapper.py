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


class ResCapsGuardWrapper(AntispoofingWrapper):
    """
    Wrapper for ResCapsGuard model (Residual Capsule Network for audio deepfake detection)
    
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
        # Model configuration
        self.d_args = {
            "nb_samp": 64600,
            "first_conv": 128,
            "filts": [70, [1, 32], [32, 32], [32, 64], [64, 64]]
        }
        self.num_capsules = 30
        self.num_iterations = 2
        
    def load_model(self, model_path: str = None, **kwargs):
        """
        Load ResCapsGuard model.
        
        Args:
            model_path: Path to model weights file. If None, uses default path.
            **kwargs: Additional arguments (not used)
        """
        try:
            import importlib.util
            current_dir = os.path.dirname(os.path.abspath(__file__))
            spec = importlib.util.spec_from_file_location(
                "rescaps_model", 
                os.path.join(current_dir, "model.py")
            )
            rescaps_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(rescaps_module)
            
            CapsuleNet = rescaps_module.CapsuleNet
            ResBlock = rescaps_module.ResBlock
        except Exception as e:
            raise ImportError(f"Failed to import ResCapsGuard model: {e}")
        
        if model_path is None:
            current_dir = os.path.dirname(os.path.abspath(__file__))
            model_path = os.path.join(current_dir, "new_capsules_changed_sinc_layer.pth")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model weights not found at {model_path}")
        
        print(f"Loading ResCapsGuard model from {model_path}...")
        
        num_class = 2
        gpu_id = 0 if torch.cuda.is_available() and self.device == 'cuda' else -1
        
        self.model = CapsuleNet(
            num_class=num_class,
            gpu_id=gpu_id,
            d_args=self.d_args,
            num_capsules=self.num_capsules,
            num_iterations=self.num_iterations,
            _block=ResBlock  # Use ResBlock
        )
        
        state_dict = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()
        
        print("ResCapsGuard model loaded successfully!")
        
    def preprocess_audio(self, audio_path: str) -> np.ndarray:
        """
        Load and preprocess audio file for ResCapsGuard model.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Preprocessed audio as numpy array
        """
        waveform, sr = torchaudio.load(audio_path)
        
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        if sr != self.target_sr:
            resampler = torchaudio.transforms.Resample(sr, self.target_sr)
            waveform = resampler(waveform)
        
        if waveform.shape[1] > self.max_samples:
            waveform = waveform[:, :self.max_samples]
        elif waveform.shape[1] < self.max_samples:
            pad_length = self.max_samples - waveform.shape[1]
            waveform = F.pad(waveform, (0, pad_length))
        
        return waveform.squeeze(0).numpy()
    
    def predict_batch(self, audio_batch: Union[np.ndarray, List[np.ndarray]]) -> np.ndarray:
        """
        Predict scores for a batch of audio samples.
        
        Args:
            audio_batch: List of preprocessed audio arrays or a single batch array
            
        Returns:
            Array of prediction scores (probability of being spoof/fake)
        """
        if isinstance(audio_batch, list):
            batch_tensor = torch.stack([torch.from_numpy(audio) for audio in audio_batch])
        else:
            batch_tensor = torch.from_numpy(audio_batch)
        
        if batch_tensor.dim() == 1:
            batch_tensor = batch_tensor.unsqueeze(0)
        
        batch_tensor = batch_tensor.to(self.device)
        
                
        with torch.no_grad():
            output, class_output = self.model(batch_tensor, random=False, dropout=0.0)
            
            fake_scores = class_output[:, 1].cpu().numpy()
        
        return fake_scores


