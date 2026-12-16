"""
Wav2Vec2-XLS-R-300M wrapper for audio deepfake detection.
"""
import sys
import os
from typing import List, Union
import numpy as np
from transformers import pipeline, AutoFeatureExtractor, AutoModelForAudioClassification
import torch
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from antispoofing_wrapper import AntispoofingWrapper


class W2V2_300Wrapper(AntispoofingWrapper):
    """
    Wrapper for Wav2Vec2-XLS-R-300M deepfake detection model.
    Model: DavidCombei/wav2vec2-xls-r-300m-deepfake-V1
    """
    
    def __init__(self, device: str = 'cuda'):
        """
        Initialize W2V2-300M wrapper.
        
        Args:
            device: Device to run inference on ('cuda' or 'cpu')
        """
        super().__init__(device)
        self.clf = None
        self.model = None
        self.feature_extractor = None
        self.use_logits = False
    
    def load_model(self, model_path: str = None, return_logits: bool = True, **kwargs):
        """
        Load the Wav2Vec2-300M model.
        
        Args:
            model_path: Optional custom model path (defaults to pretrained model)
            return_logits: If True, return raw logits instead of probabilities
            **kwargs: Additional arguments to pass to pipeline or model
        """
        if model_path is None:
            model_path = "DavidCombei/wav2vec2-xls-r-300m-deepfake-V1"
        
        self.use_logits = return_logits
        
        if return_logits:
            # Load model and feature extractor directly for logits
            self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_path)
            self.model = AutoModelForAudioClassification.from_pretrained(model_path)
            self.model.to(self.device)
            self.model.eval()
            print(f"Loaded W2V2-300M model (logits mode): {model_path}")
        else:
            # Use pipeline for probabilities
            device_id = 0 if self.device == 'cuda' else -1
            self.clf = pipeline(
                "audio-classification",
                model=model_path,
                device=device_id,
                **kwargs
            )
            print(f"Loaded W2V2-300M model (probabilities mode): {model_path}")
    
    def preprocess_audio(self, audio_path: str) -> str:
        """
        For transformers pipeline, we just return the path as it handles loading.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Audio path (pipeline handles loading internally)
        """
        if not os.path.exists(audio_path):
            raise ValueError(f"Audio file not found: {audio_path}")
        return audio_path
    
    def predict_batch(self, audio_paths: Union[str, List[str]]) -> np.ndarray:
        """
        Run inference on a batch of audio files.
        
        Args:
            audio_paths: Single path or list of paths to audio files
            
        Returns:
            Array of scores (logits or probabilities depending on return_logits setting)
            - If return_logits=True: raw logits (can be any range)
            - If return_logits=False: probabilities where 1.0 = fake, 0.0 = real
        """
        # Ensure input is a list
        if isinstance(audio_paths, str):
            audio_paths = [audio_paths]
        
        if self.use_logits:
            return self._predict_batch_logits(audio_paths)
        else:
            return self._predict_batch_probs(audio_paths)
    
    def _predict_batch_probs(self, audio_paths: List[str]) -> np.ndarray:
        """Get predictions as probabilities."""
        if self.clf is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        # Get predictions with all scores
        raw = self.clf(audio_paths, return_all_scores=True)
        
        # Extract scores for LABEL_1 (fake/spoof)
        # LABEL_0 = bonafide/real, LABEL_1 = fake/spoof
        scores = []
        for pred_scores in raw:
            # Find LABEL_1 score (fake probability)
            label_1_score = None
            for item in pred_scores:
                if item["label"] == "LABEL_1":
                    label_1_score = float(item["score"])
                    break
            
            if label_1_score is None:
                # Fallback: use the max score
                top = max(pred_scores, key=lambda x: x["score"])
                label_1_score = float(top["score"])
            
            scores.append(label_1_score)
        
        return np.array(scores)
    
    def _predict_batch_logits(self, audio_paths: List[str]) -> np.ndarray:
        """Get predictions as raw logits with proper batching."""
        if self.model is None or self.feature_extractor is None:
            raise RuntimeError("Model not loaded. Call load_model(return_logits=True) first.")

        from librosa import load as librosa_load

        speeches = []
        for audio_path in audio_paths:
            speech, sr = librosa_load(audio_path, sr=16000)
            speeches.append(speech)

        inputs = self.feature_extractor(
            speeches,  # Список, не один файл!
            sampling_rate=16000,
            return_tensors="pt",
            padding=True  # padding до максимальной длины в батче
        )

        # Шаг 3: Один forward pass для всех файлов
        with torch.no_grad():
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            outputs = self.model(**inputs)
            logits = outputs.logits  # Shape: (batch_size, 2)

        # Извлекаем LABEL_1 (fake) scores для всех файлов
        scores = logits[:, 1].cpu().numpy()

        return scores

