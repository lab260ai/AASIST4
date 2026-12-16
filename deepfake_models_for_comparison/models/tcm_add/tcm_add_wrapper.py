"""
TCM-ADD (Conformer-W2V) wrapper for anti-spoofing inference.
"""
import sys
import os
from typing import List, Union
import torch
import numpy as np
import librosa
from tqdm import tqdm
from pathlib import Path
from torch.utils.data import Dataset, DataLoader

# Add fairseq to path
current_dir = os.path.dirname(os.path.abspath(__file__))

FAIRSEQ_ROOT = Path(__file__).resolve().parents[1] / "shared_fairseq" / "fairseq"
print(FAIRSEQ_ROOT)
sys.path.insert(0, str(FAIRSEQ_ROOT))

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from antispoofing_wrapper import AntispoofingWrapper

from model import Model
from utils import pad


# https://arxiv.org/abs/2406.17376 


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


class TCMAddWrapper(AntispoofingWrapper):
    """
    Wrapper for TCM-ADD (Conformer-W2V) anti-spoofing model.
    
    This model uses Wav2Vec 2.0 features with a Conformer encoder.
    """
    
    def __init__(self, device: str = 'cuda', 
                 emb_size: int = 144,
                 heads: int = 4,
                 kernel_size: int = 31,
                 num_encoders: int = 4,
                 max_len: int = 66800,
                 xlsr_path: str = 'xlsr2_300m.pt'):
        """
        Initialize TCM-ADD wrapper.
        
        Args:
            device: Device to run inference on ('cuda' or 'cpu')
            emb_size: Embedding size (default: 144)
            heads: Number of attention heads (default: 4)
            kernel_size: Kernel size for conv module (default: 31)
            num_encoders: Number of conformer encoders (default: 4)
            max_len: Maximum audio length in samples (default: 66800, ~4.2 seconds at 16kHz)
            xlsr_path: Path to pretrained XLSR model (default: 'xlsr2_300m.pt')
        """
        super().__init__(device)
        
        self.emb_size = emb_size
        self.heads = heads
        self.kernel_size = kernel_size
        self.num_encoders = num_encoders
        self.max_len = max_len
        self.xlsr_path = xlsr_path
        self.sample_rate = 16000
    
    def load_model(self, model_path: str = None, **kwargs):
        """
        Load TCM-ADD model from checkpoint.
        
        Args:
            model_path: Path to fine-tuned model checkpoint (.pt file). 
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
            args.emb_size = self.emb_size
            args.heads = self.heads
            args.kernel_size = self.kernel_size
            args.num_encoders = self.num_encoders
            
            device_obj = torch.device(self.device)
            self.model = Model(args, device_obj)
            
            if model_path:
                print(f"Loading model checkpoint from: {model_path}")
                self.model.load_state_dict(torch.load(model_path, map_location=device_obj))
            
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
            Array of prediction scores (bonafide scores)
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        if isinstance(audio_batch, list):
            batch_tensor = torch.stack([torch.tensor(audio, dtype=torch.float32) for audio in audio_batch])
        else:
            batch_tensor = torch.tensor(audio_batch, dtype=torch.float32)
        
        if batch_tensor.dim() == 1:
            batch_tensor = batch_tensor.unsqueeze(0)
        
        batch_tensor = batch_tensor.to(self.device)
        
        with torch.no_grad():
            predictions, _ = self.model(batch_tensor)
            scores = predictions[:, 0]
        
        if scores.dim() > 1:
            scores = scores.squeeze()
        
        return scores.cpu().numpy()
    
    def evaluate(self, input_path: str, batch_size: int = 8, 
                 extensions: tuple = ('.wav', '.flac', '.mp3'),
                 show_progress: bool = True,
                 num_workers: int = 16) -> dict:
        """
        Evaluate all audio files in a directory using DataLoader with progress bar.
        
        Args:
            input_path: Path to directory containing audio files
            batch_size: Number of files to process in each batch
            extensions: Tuple of valid audio file extensions
            show_progress: Whether to show progress bar
            num_workers: Number of worker processes for DataLoader (default: 16).
                        Set to 0 to disable multiprocessing if you encounter import errors.
            
        Returns:
            Dictionary mapping file paths to their prediction scores (bonafide scores)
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
        
        # Worker init function to ensure proper imports in multiprocessing workers
        def worker_init_fn(worker_id):
            """Initialize worker process with necessary imports."""
            import numpy
            import librosa
            # Force import of numpy._typing to ensure it's available
            try:
                import numpy._typing
            except ImportError:
                pass
        
        # Create dataset and dataloader
        dataset = AudioFileDataset(audio_files, self.preprocess_audio)
        # Use worker_init_fn only if num_workers > 0
        dataloader_kwargs = {
            'batch_size': batch_size,
            'num_workers': num_workers,
            'pin_memory': False,
            'collate_fn': audio_collate_fn,
            'shuffle': False
        }
        if num_workers > 0:
            dataloader_kwargs['worker_init_fn'] = worker_init_fn
        
        dataloader = DataLoader(dataset, **dataloader_kwargs)
        
        results = {}
        error_count = 0
        
        # Process batches with tqdm progress bar
        iterator = tqdm(dataloader, desc="Processing audio files") if show_progress else dataloader
        for file_paths, audios, successes in iterator:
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
                        print(f"\nError processing {file_path}: {success}")
            
            # Skip empty batches
            if len(batch_audio) == 0:
                continue
            
            # Run inference on valid batch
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
                error_count += len(valid_files)
                continue
        
        if error_count > 0:
            print(f"\nWarning: {error_count} files failed to process")
        
        return results
    
    def predict_with_threshold(self, audio_path: str, threshold: float = -3.73) -> tuple:
        """
        Predict whether audio is bonafide or spoofed using a threshold.
        
        Args:
            audio_path: Path to audio file
            threshold: Threshold for bonafide classification (default: -3.73)
            
        Returns:
            Tuple of (score, is_bonafide)
        """
        score = self.evaluate_single(audio_path)
        is_bonafide = score > threshold
        return score, is_bonafide

