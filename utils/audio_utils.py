import torch
import random
import soundfile
import torchaudio


def pad_random(x: torch.Tensor, max_len: int = 64400):
    """
    Pad or trim an audio tensor to a fixed length.

    Args:
        x (torch.Tensor): Input audio tensor
        max_len (int): Target length

    Returns:
        torch.Tensor: Padded or trimmed audio tensor of length max_len
    """
    if x.ndim > 1:
        x = x.squeeze()
    x_len = x.shape[0]
    if x_len >= max_len:
        start = random.randint(0, x_len - max_len)
        return x[start:start + max_len]

    num_repeats = int(max_len / x_len) + 1
    padded_x = x.repeat(num_repeats)[:max_len]
    return padded_x


def load_audio(path: str):
    try:
        # Load directly as float32 to match torchaudio and save memory
        audio, sr = soundfile.read(path, dtype='float32')
        audio = torch.from_numpy(audio)
        if audio.ndim == 1:
            audio = audio.unsqueeze(0)
        else:
            audio = audio.permute(1, 0)
    except Exception as e:
        # logging.error(f"Error loading audio file {path}: {e}. Falling back to torchaudio.load")
        audio, sr = torchaudio.load(path)
    return audio, sr
