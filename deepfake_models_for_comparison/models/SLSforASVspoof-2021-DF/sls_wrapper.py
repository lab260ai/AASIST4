"""
SLS (Selective Layer Supervision) wrapper for anti-spoofing inference.
Paper: https://arxiv.org/abs/2109.01967
"""
import sys
import os
from typing import List, Union
import torch
import numpy as np
import librosa
from tqdm import tqdm
from pathlib import Path

current_dir = os.path.dirname(os.path.abspath(__file__))
FAIRSEQ_ROOT = Path(__file__).resolve().parents[1] / "shared_fairseq" / "fairseq"
print(FAIRSEQ_ROOT)
sys.path.insert(0, str(FAIRSEQ_ROOT))


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from antispoofing_wrapper import AntispoofingWrapper

from model import Model


def pad(x, max_len=64600):
    """Pad audio to max_len by repeating."""
    x_len = x.shape[0]
    if x_len >= max_len:
        return x[:max_len]
    num_repeats = int(max_len / x_len) + 1
    padded_x = np.tile(x, (1, num_repeats))[:, :max_len][0]
    return padded_x


class SLSWrapper(AntispoofingWrapper):
    """
    Wrapper for SLS (Selective Layer Supervision) anti-spoofing model.
    
    This model uses XLSR-300M features with selective layer supervision.
    Paper: https://arxiv.org/abs/2109.01967
    """
    
    def __init__(self, device: str = 'cuda',
                 max_len: int = 64600,
                 xlsr_path: str = 'weights/xlsr2_300m.pt'):
        """
        Initialize SLS wrapper.
        
        Args:
            device: Device to run inference on ('cuda' or 'cpu')
            max_len: Maximum audio length in samples (default: 64600, ~4 seconds at 16kHz)
            xlsr_path: Path to pretrained XLSR model (default: 'weights/xlsr2_300m.pt')
        """
        super().__init__(device)
        
        self.max_len = max_len
        self.xlsr_path = xlsr_path
        self.sample_rate = 16000
    
    def load_model(self, model_path: str = None, **kwargs):
        """
        Load SLS model from checkpoint.
        
        Args:
            model_path: Path to fine-tuned model checkpoint (.pth file).
                       If None, only the pretrained XLSR model will be used.
            **kwargs: Additional arguments (currently unused)
        """
        import model as model_module
        
        original_SSLModel = model_module.SSLModel
        xlsr_path = self.xlsr_path
        
        class PatchedSSLModel(original_SSLModel):
            def __init__(self, device):
                torch.nn.Module.__init__(self)
                import fairseq
                model, cfg, task = fairseq.checkpoint_utils.load_model_ensemble_and_task([xlsr_path])
                self.model = model[0]
                self.device = device
                self.out_dim = 1024
        
        model_module.SSLModel = PatchedSSLModel
        
        try:
            class Args:
                pass
            args = Args()
            
            device_obj = torch.device(self.device)
            self.model = Model(args, device_obj)
            
            # Set the SSL model to eval mode right after creation
            if hasattr(self.model, 'ssl_model') and hasattr(self.model.ssl_model, 'model'):
                self.model.ssl_model.model.eval()
                print("SSL model set to eval mode")
            
            if model_path:
                print(f"Loading model checkpoint from: {model_path}")
                state_dict = torch.load(model_path, map_location=device_obj)
                if list(state_dict.keys())[0].startswith('module.'):
                    state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
                self.model.load_state_dict(state_dict)
            
            self.model = self.model.to(device_obj)
            self.model.eval()
            print("Model loaded successfully.")
        finally:
            model_module.SSLModel = original_SSLModel
    
    def preprocess_audio(self, audio_path: str) -> np.ndarray:
        """
        Load and preprocess a single audio file.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Preprocessed audio as numpy array
        """
        audio, _ = librosa.load(audio_path, sr=self.sample_rate, mono=True)
        
        audio = pad(audio, self.max_len)
        
        return audio
    
    def predict_batch(self, audio_batch: Union[np.ndarray, List[np.ndarray]]) -> np.ndarray:
        """
        Run inference on a batch of audio samples.
        
        Args:
            audio_batch: List of preprocessed audio arrays
            
        Returns:
            Array of prediction scores (bonafide log-probabilities)
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        if isinstance(audio_batch, list):
            batch_tensor = torch.stack([torch.tensor(audio, dtype=torch.float32) for audio in audio_batch])
        else:
            batch_tensor = torch.tensor(audio_batch, dtype=torch.float32)
        
        if batch_tensor.dim() == 1:
            batch_tensor = batch_tensor.unsqueeze(0)
        
        # Ensure we have a valid batch
        if batch_tensor.size(0) == 0:
            return np.array([])
        
        batch_tensor = batch_tensor.to(self.device)
        
        with torch.no_grad():
            try:
                predictions = self.model(batch_tensor)
                scores = predictions[:, 0]  # bonafide log-probability
            except RuntimeError as e:
                if "empty" in str(e).lower() or "cat" in str(e).lower():
                    raise RuntimeError(
                        f"Model forward pass failed. This may be due to empty layer results from the SSL model. "
                        f"Original error: {e}"
                    )
                raise
        
        if scores.dim() > 1:
            scores = scores.squeeze()
        
        return scores.cpu().numpy()
    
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
            Dictionary mapping file paths to their prediction scores (bonafide log-probabilities)
        """
        if not os.path.isdir(input_path):
            raise ValueError(f"Input path {input_path} is not a valid directory")
        
        audio_files = []
        for root, _, files in os.walk(input_path):
            for file in sorted(files):
                if file.lower().endswith(extensions):
                    audio_files.append(os.path.join(root, file))
        
        if len(audio_files) == 0:
            raise ValueError(f"No audio files found in {input_path}")
        
        print(f"Found {len(audio_files)} audio files")
        print(f"Processing with batch size: {batch_size}")
        
        results = {}
        iterator = range(0, len(audio_files), batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Processing batches",
                          total=(len(audio_files) + batch_size - 1) // batch_size)
        
        for i in iterator:
            batch_files = audio_files[i:i + batch_size]
            
            batch_audio = []
            valid_files = []
            for file_path in batch_files:
                try:
                    audio = self.preprocess_audio(file_path)
                    batch_audio.append(audio)
                    valid_files.append(file_path)
                except Exception as e:
                    print(f"\nError processing {file_path}: {e}")
                    continue
            
            if len(batch_audio) == 0:
                continue
            
            try:
                scores = self.predict_batch(batch_audio)
                if isinstance(scores, np.ndarray):
                    if scores.ndim == 0:
                        scores = [scores.item()]
                    else:
                        scores = scores.tolist() if scores.ndim == 1 else scores.flatten().tolist()
                
                for file_path, score in zip(valid_files, scores):
                    results[file_path] = float(score)
            except Exception as e:
                print(f"\nError during batch inference: {e}")
                continue
        
        return results
    
    def predict_with_threshold(self, audio_path: str, threshold: float = 0.0) -> tuple:
        """
        Predict whether audio is bonafide or spoofed using a threshold on log-probability.
        
        Args:
            audio_path: Path to audio file
            threshold: Threshold for bonafide classification (default: 0.0 on log-prob scale)
            
        Returns:
            Tuple of (score, is_bonafide)
        """
        score = self.evaluate_single(audio_path)
        is_bonafide = score > threshold
        return score, is_bonafide
