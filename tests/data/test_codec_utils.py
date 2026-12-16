import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/..")

import unittest
import torch
import tempfile
from data.codec_utils import Codecs

class TestCodecs(unittest.TestCase):
    def setUp(self):
        # Generate a short dummy audio file (sine wave)
        self.sample_rate = 16000
        self.duration = 0.1  # seconds
        t = torch.linspace(0, self.duration, int(self.sample_rate * self.duration))
        self.audio = (0.5 * torch.sin(2 * torch.pi * 440 * t)).unsqueeze(0)
        self.temp_wav = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
        import torchaudio
        torchaudio.save(self.temp_wav.name, self.audio, self.sample_rate)
        self.temp_wav.close()

    def tearDown(self):
        os.unlink(self.temp_wav.name)

    def test_forward_clear(self):
        codecs = Codecs(p=1.0)  # Always apply
        # 'clear' just loads the file
        audio, sr = codecs.forward(self.temp_wav.name, 'wav')
        self.assertIsInstance(audio, torch.Tensor)
        self.assertEqual(sr, self.sample_rate)

    def test_encode_decode_mp3(self):
        audio, sr = Codecs.encode_decode_mp3(self.temp_wav.name, 'wav')
        self.assertIsInstance(audio, torch.Tensor)
        self.assertEqual(sr, self.sample_rate)

    def test_encode_decode_opus_16khz(self):
        audio, sr = Codecs.encode_decode_opus_16khz(self.temp_wav.name, 'wav')
        self.assertIsInstance(audio, torch.Tensor)
        self.assertEqual(sr, self.sample_rate)

    def test_encode_decode_opus_8khz(self):
        audio, sr = Codecs.encode_decode_opus_8khz(self.temp_wav.name, 'wav')
        self.assertIsInstance(audio, torch.Tensor)
        self.assertEqual(sr, self.sample_rate)

    def test_encode_decode_speex_8khz(self):
        audio, sr = Codecs.encode_decode_speex_8khz(self.temp_wav.name, 'wav')
        self.assertIsInstance(audio, torch.Tensor)
        self.assertEqual(sr, self.sample_rate)

    def test_encode_decode_ulaw(self):
        audio, sr = Codecs.encode_decode_ulaw(self.temp_wav.name, 'wav')
        self.assertIsInstance(audio, torch.Tensor)
        self.assertEqual(sr, 16000)

    def test_encode_decode_alaw(self):
        audio, sr = Codecs.encode_decode_alaw(self.temp_wav.name, 'wav')
        self.assertIsInstance(audio, torch.Tensor)
        self.assertEqual(sr, 16000)

    def test_encode_decode_g722(self):
        audio, sr = Codecs.encode_decode_g722(self.temp_wav.name, 'wav')
        self.assertIsInstance(audio, torch.Tensor)
        self.assertEqual(sr, self.sample_rate)


if __name__ == '__main__':
    unittest.main()
