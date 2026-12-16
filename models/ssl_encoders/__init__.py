"""SSL encoders package for AASIST3.1.

This package contains SSL encoder implementations for AASIST3.1.
"""

from .wavlm import WavLMEncoder, WavLMWeightedEncoder
from .w2v2 import Wav2Vec2Encoder, Wav2Vec2WeightedEncoder, Wav2Vec2GatedEncoder
#from .xcodec2 import Xcodec2Encoder
from .whisper import WhisperEncoder
from .w2v_bert_2 import W2VBERT2Encoder
from .qwen_omni_aut import QwenOmniEncoder
from .redimnet import RedimnetEncoder
from .simam_resnet100 import SimAMResNet100Encoder
from .usm import USMEncoder
from .omniasr import Wav2Vec2OmniASREncoder, Wav2Vec2OmniASRWeightedEncoder, Wav2Vec2OmniASRGatedEncoder
