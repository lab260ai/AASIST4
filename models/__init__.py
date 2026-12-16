"""AASIST3.1 models package.

This package contains all model components for the AASIST3.1 framework.
"""

# Import registry first
from .registry import ModelRegistry


# Import SSL encoders
from .ssl_encoders import (
    Wav2Vec2Encoder,
    WavLMEncoder,
    W2VBERT2Encoder,
    QwenOmniEncoder,
    USMEncoder,
    Wav2Vec2GatedEncoder
)

# Import bridges
from .bridge import LinearBridge, MLPBridge

# Import AASIST models
from .kan_aasist import KANAASIST, MLP, AASIST_MHSA, AASIST_TrainableFusion
from .aasist_classic import ClassicAASIST
from .ecapa import ECAPA_TDNN
from .conformer import ConformerEncoder

# Import wrappers
from .wrappers import FullModel

# Optional backends: Mamba CUDA dependencies are imported only on construction.
from .nes2net import Nes2NetBackend, BackendIdentity
from .xlsr_mamba import XLSRMambaBackend
