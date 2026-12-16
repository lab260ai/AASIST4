"""WeSpeaker-style SimAM ResNet100 encoder for AASIST3.1."""
import math
from typing import Optional, List

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from ..registry import ModelRegistry


class SimAM(nn.Module):
    """Simple, parameter-free attention module (SimAM)."""

    def __init__(self, lambda_val: float = 1e-4):
        super().__init__()
        self.lambda_val = lambda_val

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        b, c, h, w = x.shape
        n = h * w - 1
        if n <= 0:
            return x
        mu = x.mean(dim=(2, 3), keepdim=True)
        x_mu = x - mu
        var = (x_mu * x_mu).sum(dim=(2, 3), keepdim=True) / n
        e = (x_mu * x_mu) / (4 * (var + self.lambda_val)) + 0.5
        return x * torch.sigmoid(e)


class BasicBlockSimAM(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1, simam_lambda: float = 1e-4):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)
        self.simam = SimAM(simam_lambda)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        out = F.relu(out)
        out = self.simam(out)
        return out


class BottleneckSimAM(nn.Module):
    expansion = 4

    def __init__(self, in_planes: int, planes: int, stride: int = 1, simam_lambda: float = 1e-4):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(
            planes, self.expansion * planes, kernel_size=1, bias=False
        )
        self.bn3 = nn.BatchNorm2d(self.expansion * planes)
        self.simam = SimAM(simam_lambda)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out = out + self.shortcut(x)
        out = F.relu(out)
        out = self.simam(out)
        return out


class SimAMResNet(nn.Module):
    def __init__(
        self,
        block: nn.Module,
        num_blocks: List[int],
        m_channels: int = 32,
        feat_dim: int = 80,
        simam_lambda: float = 1e-4,
    ):
        super().__init__()
        self.in_planes = m_channels
        self.feat_dim = feat_dim
        self.stats_dim = int(feat_dim / 8) * m_channels * 8

        self.conv1 = nn.Conv2d(1, m_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(m_channels)
        self.layer1 = self._make_layer(block, m_channels, num_blocks[0], stride=1, simam_lambda=simam_lambda)
        self.layer2 = self._make_layer(block, m_channels * 2, num_blocks[1], stride=2, simam_lambda=simam_lambda)
        self.layer3 = self._make_layer(block, m_channels * 4, num_blocks[2], stride=2, simam_lambda=simam_lambda)
        self.layer4 = self._make_layer(block, m_channels * 8, num_blocks[3], stride=2, simam_lambda=simam_lambda)

    def _make_layer(
        self, block: nn.Module, planes: int, num_blocks: int, stride: int, simam_lambda: float
    ) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for layer_stride in strides:
            layers.append(block(self.in_planes, planes, layer_stride, simam_lambda))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def _get_frame_level_feat(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)  # (B, T, F) => (B, F, T)
        x = x.unsqueeze(1)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        return out

    def get_frame_level_feat(self, x: torch.Tensor) -> torch.Tensor:
        out = self._get_frame_level_feat(x)
        out = out.transpose(1, 3)
        out = torch.flatten(out, 2, -1)
        return out  # (B, T, D)

    def forward(self, x: torch.Tensor):
        return self.get_frame_level_feat(x)


def SimAMResNet100(
    feat_dim: int,
    simam_lambda: float = 1e-4,
):
    # ResNet100 commonly uses bottleneck blocks with [3, 13, 30, 3]
    return SimAMResNet(
        BottleneckSimAM,
        [3, 13, 30, 3],
        feat_dim=feat_dim,
        simam_lambda=simam_lambda,
    )

@ModelRegistry.register_ssl_encoder("simam_resnet100")
class SimAMResNet100Encoder(nn.Module):
    """Упрощенный SimAM ResNet100 с базовым log-mel извлечением."""

    def __init__(
        self,
        feat_dim: int = 80,
        m_channels: int = 32,
        sample_rate: int = 16000,
        frame_length: int = 25,
        frame_shift: int = 10,
        num_mel_bins: int = 80,
        simam_lambda: float = 1e-4,
        proj_out_dim: Optional[int] = 200,
        weights_path: Optional[str] = None,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.num_mel_bins = num_mel_bins

        # Параметры STFT
        self.win_length = int(sample_rate * frame_length / 1000)
        self.hop_length = int(sample_rate * frame_shift / 1000)
        self.n_fft = 2 ** int(torch.ceil(torch.log2(torch.tensor(self.win_length))).item())

        # Mel filters
        self.mel_filters = torchaudio.functional.melscale_fbanks(
            n_freqs=self.n_fft // 2 + 1,
            f_min=20,
            f_max=sample_rate // 2,
            n_mels=num_mel_bins,
            sample_rate=sample_rate,
        )

        # ResNet модель
        self.model = SimAMResNet(
            BottleneckSimAM,
            [3, 13, 30, 3],
            m_channels=m_channels,
            feat_dim=feat_dim,
            simam_lambda=simam_lambda,
        )

        # Проекция
        frame_out_dim = self.model.stats_dim * BottleneckSimAM.expansion
        self.proj = nn.Linear(51, proj_out_dim) if proj_out_dim else nn.Identity()

        if weights_path:
            self._load_weights(weights_path)

    def _load_weights(self, weights_path: str) -> None:
        checkpoint = torch.load(weights_path, map_location="cpu")
        state_dict = checkpoint.get("state_dict", checkpoint.get("model", checkpoint))

        cleaned = {}
        for key, value in state_dict.items():
            new_key = key
            for prefix in ("module.", "model.", "backbone.", "encoder."):
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix):]
            cleaned[new_key] = value

        self.model.load_state_dict(cleaned, strict=False)
        print("Weights loaded successfully")

    def _extract_log_mel(self, wavs: torch.Tensor) -> torch.Tensor:
        """Извлекает log-mel спектрограмму из батча аудио."""
        wavs = wavs.float()

        # Padding если нужно
        if wavs.size(1) < self.win_length:
            pad_len = self.win_length - wavs.size(1)
            wavs = torch.nn.functional.pad(wavs, (0, pad_len))

        # STFT
        window = torch.hann_window(self.win_length, device=wavs.device, dtype=wavs.dtype)
        spec = torch.stft(
            wavs,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            center=False,
            return_complex=True,
        )

        # Power spectrogram
        power_spec = spec.abs().pow(2.0)  # (B, F, T)

        # Mel spectrogram
        mel_filters = self.mel_filters.to(device=wavs.device, dtype=wavs.dtype)
        mel_spec = torch.matmul(power_spec.transpose(1, 2), mel_filters).transpose(1, 2)  # (B, mel, T)

        # Log mel
        log_mel = torch.log(torch.clamp(mel_spec, min=1e-10))

        # (B, mel, T) -> (B, T, mel)
        return log_mel.transpose(1, 2)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim == 3:
            inputs = inputs.squeeze(-1)

        feats = self._extract_log_mel(inputs)
        frame_level = self.model.get_frame_level_feat(feats)

        return self.proj(frame_level.transpose(-1, -2)).transpose(-1, -2)
