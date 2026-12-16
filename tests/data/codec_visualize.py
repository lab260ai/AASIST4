import os
import argparse
from typing import List, Tuple

import torch
import torchaudio
import matplotlib.pyplot as plt

from data.codec_utils import Codecs


def save_mel_spectrogram(waveform: torch.Tensor, sample_rate: int, out_path: str) -> None:
	if waveform.dim() > 1:
		waveform = waveform.squeeze()
	mel = torchaudio.transforms.MelSpectrogram(sample_rate=sample_rate, n_fft=1024, hop_length=256, n_mels=128)(waveform.unsqueeze(0))
	mel_db = torchaudio.transforms.AmplitudeToDB(top_db=80)(mel)
	plt.figure(figsize=(8, 4))
	plt.imshow(mel_db.squeeze(0).numpy(), origin='lower', aspect='auto', cmap='magma')
	plt.colorbar(label='dB')
	plt.xlabel('Frames')
	plt.ylabel('Mel bins')
	plt.tight_layout()
	plt.savefig(out_path)
	plt.close()


def run_codecs(input_wav: str, out_dir: str) -> None:
	os.makedirs(out_dir, exist_ok=True)

	# Save spectrogram for the original (clear) audio
	clear_audio, clear_sr = Codecs().forward(input_wav, 'wav', no_law=True)
	save_mel_spectrogram(clear_audio, clear_sr, os.path.join(out_dir, 'clear.png'))

	# List of (friendly_name, function)
	codec_calls: List[Tuple[str, callable]] = [
		('mp3', Codecs.encode_decode_mp3),
		('opus_16khz', Codecs.encode_decode_opus_16khz),
		('opus_8khz', Codecs.encode_decode_opus_8khz),
		('speex_8khz', Codecs.encode_decode_speex_8khz),
		('ulaw', Codecs.encode_decode_ulaw),
		('alaw', Codecs.encode_decode_alaw),
		('g722', Codecs.encode_decode_g722),
		('amr', Codecs.encode_decode_amr),
	]

	for name, fn in codec_calls:
		try:
			audio, sr = fn(input_wav, 'wav')
			save_mel_spectrogram(audio, sr, os.path.join(out_dir, f'{name}.png'))
		except Exception as e:
			print(f'[WARN] Skipping {name}: {e}')


if __name__ == '__main__':
	parser = argparse.ArgumentParser(description='Run codecs and save spectrograms.')
	parser.add_argument('--wav', required=True, help='Path to input WAV file')
	parser.add_argument('--outdir', required=True, help='Directory to save spectrogram PNGs')
	args = parser.parse_args()

	run_codecs(args.wav, args.outdir)
