import os
import sys
import torch
import torchaudio
import numpy as np
from typing import List, Union

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from antispoofing_wrapper import AntispoofingWrapper


class AASIST3Wrapper(AntispoofingWrapper):
    """
    Wrapper for AASIST3 model (KAN-Enhanced AASIST Speech Deepfake Detection)
    
    The model expects:
    - Sample rate: 16kHz
    - Audio length: 64600 samples (~4 seconds)
    - Input: raw waveform
    - Output: 0 = bonafide (real), 1 = spoof (fake)
    """
    
    def __init__(self, device='cuda'):
        super().__init__(device)
        self.target_sr = 16000
        self.max_samples = 64600
    
    def _transform_state_dict(self, state_dict):
        """
        Transform state_dict to handle parametrizations mismatch.
        
        Converts parametrizations format (parametrizations.weight.original0/1)
        to expected format (weight_g/weight_v) for weight normalization layers.
        
        The saved model has parametrizations stored as:
        "module.path.parametrizations.weight.original0" -> "module.path.weight_g"
        "module.path.parametrizations.weight.original1" -> "module.path.weight_v"
        """
        transformed = {}
        
        for key, value in state_dict.items():
            # Check if this is a parametrization key that needs transformation
            if '.parametrizations.weight.original0' in key:
                # Convert parametrizations.weight.original0 to weight_g
                # Example: "w2v_encoder.model.encoder.pos_conv_embed.conv.parametrizations.weight.original0"
                # -> "w2v_encoder.model.encoder.pos_conv_embed.conv.weight_g"
                new_key = key.replace('.parametrizations.weight.original0', '.weight_g')
                transformed[new_key] = value
            elif '.parametrizations.weight.original1' in key:
                # Convert parametrizations.weight.original1 to weight_v
                new_key = key.replace('.parametrizations.weight.original1', '.weight_v')
                transformed[new_key] = value
            else:
                # Keep other keys as-is (including keys that don't need transformation)
                transformed[key] = value
        
        return transformed
        
    def load_model(self, model_path: str = "MTUCI/AASIST3", **kwargs):
        """
        Load AASIST3 model from Hugging Face Hub or local path.
        
        Args:
            model_path: Path to model or Hugging Face Hub identifier
            **kwargs: Additional arguments passed to from_pretrained
        """
        try:
            from model import aasist3
        except ImportError:
            raise ImportError(
                "Failed to import AASIST3 model. Make sure you're in the correct directory "
                "and the model package is available."
            )
        
        print(f"Loading AASIST3 model from {model_path}...")
        
        # Try loading with PyTorchModelHubMixin first
        try:
            self.model = aasist3.from_pretrained(model_path, **kwargs)
        except Exception as e:
            # If PyTorchModelHubMixin fails (e.g., 404 for pytorch_model.bin),
            # try loading safetensors manually
            error_msg = str(e).lower()
            if "404" in error_msg or "not found" in error_msg or "pytorch_model.bin" in error_msg:
                print("PyTorchModelHubMixin failed, trying to load safetensors manually...")
                try:
                    from huggingface_hub import hf_hub_download
                    from safetensors.torch import load_file
                    
                    # Download model file
                    cache_dir = kwargs.get('cache_dir', None)
                    model_path_safetensors = hf_hub_download(
                        repo_id=model_path,
                        filename="model.safetensors",
                        cache_dir=cache_dir
                    )
                    
                    # Create model instance with default parameters
                    # (PyTorchModelHubMixin should handle config, but we use defaults as fallback)
                    self.model = aasist3()
                    
                    # Load weights from safetensors
                    state_dict = load_file(model_path_safetensors)
                    
                    # Transform state_dict to handle parametrizations mismatch
                    # The saved model has parametrizations stored as:
                    # "parametrizations.weight.original0" and "parametrizations.weight.original1"
                    # But the current model expects: "weight_g" and "weight_v"
                    transformed_state_dict = self._transform_state_dict(state_dict)
                    
                    # Load with strict=False to ignore any remaining mismatches
                    missing_keys, unexpected_keys = self.model.load_state_dict(
                        transformed_state_dict, strict=False
                    )
                    if missing_keys:
                        print(f"Warning: Missing keys in state_dict: {missing_keys[:5]}...")
                    if unexpected_keys:
                        print(f"Warning: Unexpected keys in state_dict: {unexpected_keys[:5]}...")
                    print("Model loaded successfully from safetensors!")
                except Exception as e2:
                    raise RuntimeError(
                        f"Failed to load model from HuggingFace. "
                        f"PyTorchModelHubMixin error: {e}. "
                        f"Manual safetensors loading error: {e2}"
                    ) from e2
            else:
                raise
        
        self.model.to(self.device)
        self.model.eval()
        print("AASIST3 model loaded successfully!")
        
    def preprocess_audio(self, audio_path: str) -> np.ndarray:
        """
        Load and preprocess audio file for AASIST3 model.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Preprocessed audio as numpy array (1D array of shape [samples])
        """
        audio, sr = torchaudio.load(audio_path)
        
        if sr != self.target_sr:
            audio = torchaudio.transforms.Resample(sr, self.target_sr)(audio)
        
        # Convert to mono if stereo
        if audio.shape[0] > 1:
            audio = torch.mean(audio, dim=0, keepdim=True)
        
        # Pad or trim to target length
        if audio.shape[1] < self.max_samples:
            audio = torch.nn.functional.pad(audio, (0, self.max_samples - audio.shape[1]))
        else:
            audio = audio[:, :self.max_samples]
        
        # Return 1D numpy array
        return audio.squeeze().numpy()  # Remove all dimensions of size 1
    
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
        
        # Ensure we have 2D input: [batch_size, samples]
        if batch_tensor.dim() == 1:
            batch_tensor = batch_tensor.unsqueeze(0)
        
        # Model expects 2D input [batch, samples], not 3D
        batch_tensor = batch_tensor.to(self.device)
        
        with torch.no_grad():
            output = self.model(batch_tensor)
            spoof_scores = output[:, 0].cpu().numpy()
        
        return spoof_scores


