# from torch_audiomentations import PitchShift, AddColoredNoise, SpliceOut, LowPassFilter, ApplyImpulseResponse, \
#     Gain, BandStopFilter, AddBackgroundNoise, Compose
from torch_audiomentations import PitchShift, SpliceOut, ApplyImpulseResponse, \
    Gain, AddBackgroundNoise, Compose, BandPassFilter, BandStopFilter, LowPassFilter, HighPassFilter

import torch
import torch.nn as nn
import random
import torchaudio.functional as F
import sys, os
from pathlib import Path
# Add project root to path to allow imports when running script directly
if __name__ == "__main__" or not any("pytest" in arg or "unittest" in arg for arg in sys.argv):
    project_root = os.path.dirname(os.path.dirname(os.path.abspath('./AASIST3.1')))
    print(project_root)
    if project_root not in sys.path:
        sys.path.append(project_root)

from data.rawboost import process_Rawboost_feature
from data.codec_utils import Codecs


class Augmentor(nn.Module):
    def __init__(self, cfg, rawboost_cfg):
        super().__init__()
        self.augs = Compose([
            SpliceOut(
                max_width=cfg["spliceout"]["max_width"],
                p_mode="per_example",
                p=cfg["spliceout"]["p"],
                sample_rate=cfg["spliceout"]["sample_rate"],
                output_type="tensor"
            ),
            AddBackgroundNoise(
                cfg["background_noise"]["path"],
                p=cfg["background_noise"]["p"],
                max_snr_in_db=cfg["background_noise"]["max_snr_in_db"],
                sample_rate=cfg["spliceout"]["sample_rate"],
                output_type="tensor"
            ),
            ApplyImpulseResponse(
                cfg["rir"]["path"],
                p=cfg["rir"]["p"],
                sample_rate=cfg["spliceout"]["sample_rate"],
                p_mode="per_example",
                output_type="tensor"
            ),
            PitchShift(
                p=cfg["pitch_shift"]["p"],
                p_mode="per_example",
                sample_rate=cfg["spliceout"]["sample_rate"],
                output_type="tensor"
            ),
            SpeedPerturbation(
                speeds=[0.9, 1.1],
                p=cfg["speed"]["p"],
                integer_sample_rates=bool(cfg.get("safe_audio_shapes", False)),
            ),
            TimeMask(
                p=cfg["time_mask"]["p"],
                min_band_part=cfg["time_mask"]["min_band_part"],
                max_band_part=cfg["time_mask"]["max_band_part"]
            ),
            Gain(
                p=cfg["gain"]["p"],
                p_mode="per_example",
                sample_rate=cfg["spliceout"]["sample_rate"],
                output_type="tensor"
            )
        ])
        self.filters = [
            BandPassFilter(
                p=1,
                p_mode="per_example",
                sample_rate=cfg["spliceout"]["sample_rate"],
                output_type="tensor"
            ),
            BandStopFilter(
                p=1,
                p_mode="per_example",
                sample_rate=cfg["spliceout"]["sample_rate"],
                output_type="tensor"
            ),
            LowPassFilter(
                p=1,
                p_mode="per_example",
                sample_rate=cfg["spliceout"]["sample_rate"],
                output_type="tensor"
            ),
            HighPassFilter(
                p=1,
                p_mode="per_example",
                sample_rate=cfg["spliceout"]["sample_rate"],
                output_type="tensor"
            )
        ]
        self.cfg = cfg
        self.rawboost_cfg = rawboost_cfg

    def forward(self, audio, sr):
        safe_shapes = bool(self.cfg.get("safe_audio_shapes", False))
        if safe_shapes:
            # Dataset items may be mono (T,) after stereo downmix. The composed
            # transforms require (batch, channels, time), added below.
            if audio.ndim == 1:
                audio = audio.unsqueeze(0)
            elif audio.ndim == 3 and audio.shape[:2] == (1, 1):
                audio = audio.squeeze(0)
            if audio.ndim != 2 or audio.shape[0] != 1:
                raise ValueError(f'Expected one mono waveform, got {tuple(audio.shape)}')
        # Store original peak level BEFORE any augmentations for RIR normalization
        # We'll normalize if RIR is enabled in config (regardless of whether it actually applied)
        original_peak = None
        if self.cfg["rir"]["p"] > 0:
            original_peak = torch.abs(audio).max()
        
        if self.cfg["rawboost"] is not None and self.rawboost_cfg is not None:
            if torch.rand(1) < self.cfg["rawboost"]["p"]:
                audio = process_Rawboost_feature(
                    audio.squeeze(0).numpy(),
                    sr,
                    self.rawboost_cfg, self.cfg["rawboost"]["algo"]
                )
                audio = torch.FloatTensor(audio).unsqueeze(0)
        try:
            audio_before_augs = audio.clone()
            audio = self.augs(audio.unsqueeze(0), sample_rate=sr)
            
            # Normalize after augmentations if RIR is enabled in config
            # This compensates for volume reduction that RIR typically causes
            if original_peak is not None and original_peak > 0:
                current_peak = torch.abs(audio).max()
                if current_peak > 0:
                    # Only normalize if audio became quieter (RIR was likely applied)
                    # Scale to match original peak level (with safety margin to avoid clipping)
                    if current_peak < original_peak * 0.8:  # Only if significantly quieter
                        scale_factor = (original_peak / current_peak) * 0.95  # 0.95 to prevent clipping
                        audio = audio * scale_factor
            
            if torch.rand(1) < self.cfg["filters"]["p"]:
                audio = self.filters[random.randint(0, len(self.filters) - 1)](audio, sample_rate=sr)
            return audio
        except Exception as e:
            if safe_shapes:
                raise
            print(e)


class TimeMask(nn.Module):
    """
    Make a randomly chosen part of the audio silent.
    Inspired by https://arxiv.org/pdf/1904.08779.pdf
    """

    def __init__(
            self,
            min_band_part: float = 0.0,
            max_band_part: float = 0.5,
            fade: bool = False,
            p: float = 0.5,
    ):
        """
        :param min_band_part: Minimum length of the silent part as a fraction of the
            total sound length. Must be between 0.0 and 1.0
        :param max_band_part: Maximum length of the silent part as a fraction of the
            total sound length. Must be between 0.0 and 1.0
        :param fade: When set to True, a linear fade-in and fade-out is added to the silent part.
            This can smooth out unwanted abrupt changes between consecutive samples, which might
            otherwise sound like transients/clicks/pops.
        :param p: The probability of applying this transform
        """
        super().__init__()
        if min_band_part < 0.0 or min_band_part > 1.0:
            raise ValueError("min_band_part must be between 0.0 and 1.0")
        if max_band_part < 0.0 or max_band_part > 1.0:
            raise ValueError("max_band_part must be between 0.0 and 1.0")
        if min_band_part > max_band_part:
            raise ValueError("min_band_part must not be greater than max_band_part")
        self.min_band_part = min_band_part
        self.max_band_part = max_band_part
        self.fade = fade
        self.p = p

    def forward(self, samples: torch.Tensor, sample_rate: int = 16000) -> torch.Tensor:
        """
        Applies the TimeMask to the input audio.

        Args:
            samples: Input audio tensor of shape (batch, channels, time).
            sample_rate: The sample rate of the audio.

        Returns:
            The masked audio tensor.
        """

        if torch.rand(1) < self.p:
            new_samples = samples.clone()
            batch_size, num_channels, num_samples = new_samples.shape

            t = random.randint(
                int(num_samples * self.min_band_part),
                int(num_samples * self.max_band_part),
            )
            t0 = random.randint(0, num_samples - t)

            mask = torch.zeros(t, device=new_samples.device, dtype=new_samples.dtype)

            if self.fade:
                fade_length = min(int(sample_rate * 0.01), int(t * 0.1))
                mask[:fade_length] = torch.linspace(1, 0, fade_length, device=new_samples.device, dtype=samples.dtype)
                mask[-fade_length:] = torch.linspace(0, 1, fade_length, device=new_samples.device, dtype=samples.dtype)

            # Expand mask to match the input shape
            mask = mask.view(1, 1, -1).expand(batch_size, num_channels, -1)

            new_samples[:, :, t0:t0 + t] = new_samples[:, :, t0:t0 + t] * mask
            return new_samples  # возвращаем изменённую копию
        else:
            return samples.clone()


class SpeedPerturbation(nn.Module):
    def __init__(self, speeds=[0.9, 1.1], p=0.1, sr=16000, integer_sample_rates=False):
        super(SpeedPerturbation, self).__init__()
        self.speeds = speeds
        self.p = p
        self.sr = sr
        self.integer_sample_rates = integer_sample_rates

    def forward(self, x):
        if torch.rand(1) < self.p:
            speed = random.sample(self.speeds, 1)[0]
            target_rate = int(round(self.sr * speed)) if self.integer_sample_rates else self.sr * speed
            result = F.resample(x, self.sr, target_rate, lowpass_filter_width=6)
            return result
        return x


if __name__ == "__main__":
    import torchaudio
    import os
    import sys
    from pathlib import Path
    
    # Add project root to path to allow imports
    project_root = Path(__file__).parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    
    from data.rawboost import RawBoostCfg
    from utils.audio_utils import load_audio
    
    # Configuration
    SAMPLE_SPEECH = "/home/kirill/AASIST3.1/000028_RUSLAN.wav"  # Change to your audio file path
    RIR_PATH = "/home/kirill/mnt/users_4tb/datasets/RIRS_NOISES"  # Change to your RIR directory
    OUTPUT_PATH = "/home/kirill/AASIST3.1/000028_RUSLAN_rir.wav"  # Output file path
    SAMPLE_RATE = 16000  # Sample rate (must be a number, not a file path)
    
    # Create config with only RIR enabled
    cfg = {
        "spliceout": {"max_width": 0.1, "p": 0.0, "sample_rate": SAMPLE_RATE},  # Disabled
        "background_noise": {"path": "/home/kirill/mnt/users_4tb/datasets/musan", "p": 0.0, "max_snr_in_db": 10},  # Disabled
        "rir": {"path": RIR_PATH, "p": 1.0},  # RIR enabled with probability 1.0
        "pitch_shift": {"p": 0.0},  # Disabled
        "speed": {"p": 0.0},  # Disabled
        "time_mask": {"p": 0.0, "min_band_part": 0.0, "max_band_part": 0.2},  # Disabled
        "gain": {"p": 0.0},  # Disabled
        "rawboost": {"p": 0.0},  # Disabled
        "filters": {"p": 1.0}  # Disabled
    }
    
    audio, sr = load_audio(SAMPLE_SPEECH)
    
    # Handle multi-channel audio
    if audio.ndim < 2:
        audio = audio.unsqueeze(0)
    if audio.shape[0] > 1:
        audio = audio.mean(dim=0).unsqueeze(0)
    
    # Resample if needed
    if sr != SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(sr, SAMPLE_RATE)
        audio = resampler(audio)
        sr = SAMPLE_RATE
    augmentor = Augmentor(cfg, RawBoostCfg())
    
    # Apply RIR augmentation
    # Augmentor expects audio in shape (batch, channels, time)
    audio_with_rir = augmentor(audio, sr)
    
    # Handle output shape
    if audio_with_rir.ndim > 1:
        if audio_with_rir.shape[0] == 1:
            audio_with_rir = audio_with_rir.squeeze(0)
        elif audio_with_rir.shape[0] > 1:
            audio_with_rir = audio_with_rir.mean(dim=0)

    # Save the result
    # Ensure audio is in correct format for saving: (channels, time)
    if audio_with_rir.ndim == 1:
        audio_to_save = audio_with_rir.unsqueeze(0)
    else:
        audio_to_save = audio_with_rir

    torchaudio.save(OUTPUT_PATH, audio_to_save, sr)
    print(f"Saved RIR-processed audio to: {OUTPUT_PATH}")

