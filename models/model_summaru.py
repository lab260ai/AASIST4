# AASIST-mlp
# ==================================================
# Model Parameter Count
# ==================================================
# Total parameters: 315,986,574
# SSL Encoder: 315,437,696
# Bridge: 147,712
# AASIST: 426,766
# ==================================================

# AASIST-KAN
# ==================================================
# Model Parameter Count
# ==================================================
# Total parameters: 318,948,883
# SSL Encoder: 315,437,696
# Bridge: 147,712
# AASIST: 3,363,475
# ==================================================

from json import encoder
import sys
import os

# Set TMPDIR to a larger partition to avoid "No space left on device" errors
# especially when using pydub/ffmpeg which create temp files.
# Make sure this directory exists: mkdir -p /data/home/maslov/tmp
os.environ["TMPDIR"] = "/tmp"

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import hydra
from hydra.utils import instantiate
import warnings
import torch, torchinfo
warnings.filterwarnings("ignore", category=UserWarning, module="hydra")
warnings.filterwarnings("ignore", category=FutureWarning, message=".*torch_audiomentations.*")


@hydra.main(config_path=os.getenv("CONFIG_PATH", "../configs"), config_name='config', version_base="1.1")
def main(cfg):
    model = instantiate(cfg["model"])

    params = model.count_parameters()

    print("\n" + "=" * 50)
    print("Model Parameter Count")
    print("=" * 50)
    print(f"Total parameters: {params['total']:,}")
    print(f"SSL Encoder: {params['ssl_encoder']:,}")
    print(f"Bridge: {params['bridge']:,}")
    print(f"AASIST: {params['aasist']:,}")
    print("=" * 50)

    # Test forward pass with batch of fake wav files
    print("\n" + "=" * 50)
    print("Testing Forward Pass with Batch of WAV Files")
    print("=" * 50)

    # Set model to eval mode for inference
    model.eval()

    # Generate fake wav batch: (batch_size, sequence_length)
    batch_size = 4
    sequence_length = 64600 
    fake_wav_batch = torch.randn(batch_size, sequence_length)
    # fake_wav_batch = torch.randn(batch_size, 201, 128)

    print(f"Input shape: {fake_wav_batch.shape}")

    # Forward pass
    with torch.no_grad():
        output = model(fake_wav_batch)

    print(f"\nOutput shape: {output.shape}")

    # # Check output shape (should be batch_size x num_classes, typically 2 for binary classification)
    # expected_shape = (batch_size, 2)
    # if output.shape == expected_shape:
    #     print(f"✓ Output shape matches expected shape: {expected_shape}")
    # else:
    #     print(f"✗ Output shape {output.shape} does not match expected shape {expected_shape}")

    print("=" * 50)
    torchinfo.summary(model, input_size=fake_wav_batch.shape, depth=3, device='cpu', col_names=[
        # "num_params",
        # "mult_adds",
        # "trainable",
        "input_size",
        "output_size",
    ])


if __name__ == "__main__":
    main()
