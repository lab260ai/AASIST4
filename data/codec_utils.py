from io import BytesIO
import random
import gc

import torch
import torchaudio, soundfile
from pydub import AudioSegment
from torch import nn


class Codecs(nn.Module):
    def __init__(self, p=0.2):

        self.codecs = ["mp3", "opus_8khz", "opus_16k", "clear", "g722", "alaw", "mulaw", "speex_8khz", "amr"]
        self.codecs_no_law = ["opus_16k", "mp3", "opus_8khz", "clear", "g722", "speex_8khz", "amr"]
        # gsm
        super().__init__()
        self.p = p

    def forward(self, audio, in_format, no_law=False):
        if torch.rand(1) < self.p:
            if no_law:
                target_codec = random.choice(self.codecs_no_law)
            else:
                target_codec = random.choice(self.codecs)

            try:
                if target_codec == "opus_16k":
                    return self.encode_decode_opus_16khz(audio, in_format)
                if target_codec == "amr":
                    return self.encode_decode_amr(audio, in_format)
                if target_codec == "mp3":
                    return self.encode_decode_mp3(audio, in_format)
                if target_codec == "opus_8khz":
                    return self.encode_decode_opus_8khz(audio, in_format)
                if target_codec == "speex_8khz":
                    return self.encode_decode_speex_8khz(audio, in_format)
                if target_codec == "mulaw":
                    return self.encode_decode_ulaw(audio, in_format)
                if target_codec == "alaw":
                    return self.encode_decode_alaw(audio, in_format)
                if target_codec == "g722":
                    return self.encode_decode_g722(audio, in_format)
                # if target_codec == "gsm":
                #    return self.encode_decode_gsm(audio, in_format)
            except Exception as e:
                # If codec application fails, fall back to simple load
                pass

        data, sr = soundfile.read(audio)
        tensor = torch.from_numpy(data).float()
        return tensor, sr

    @staticmethod
    def encode_decode_opus_16khz(input_file, in_format):
        bitrate = random.uniform(6.0, 30.0)  # Random bitrate within range
        audio = None
        decoded_audio = None
        enc_buf = BytesIO()
        wav_buf = BytesIO()
        try:
            audio = AudioSegment.from_file(input_file, format=in_format)
            audio = audio.set_frame_rate(16000)
            audio.export(enc_buf, format="opus", bitrate=f"{bitrate}k")

            enc_buf.seek(0)
            decoded_audio = AudioSegment.from_file(enc_buf, codec="opus")
            decoded_audio = decoded_audio.set_frame_rate(16000)

            # Free original audio memory
            del audio
            audio = None

            decoded_audio.export(wav_buf, format="wav")
            wav_buf.seek(0)
            data, sr = soundfile.read(wav_buf)
            tensor = torch.from_numpy(data).float()

            return tensor, sr
        finally:
            enc_buf.close()
            wav_buf.close()
            if audio is not None: del audio
            if decoded_audio is not None: del decoded_audio

    @staticmethod
    def encode_decode_ulaw(input_file, in_format):
        audio = None
        decoded_audio = None
        enc_buf = BytesIO()
        wav_buf = BytesIO()
        try:
            audio = AudioSegment.from_file(input_file, format=in_format)
            audio = audio.set_frame_rate(8000)
            audio.export(enc_buf, format="mulaw", bitrate=f"{64}k")

            enc_buf.seek(0)
            decoded_audio = AudioSegment.from_file(enc_buf, format="mulaw")

            del audio
            audio = None

            decoded_audio.export(wav_buf, format="wav")
            wav_buf.seek(0)
            data, _ = soundfile.read(wav_buf)
            tensor = torch.from_numpy(data).float()

            # Resample needs to be done on tensor or AudioSegment
            # Original code did it on tensor
            resampler = torchaudio.transforms.Resample(8000, 16000)
            return resampler(tensor), 16000
        finally:
            enc_buf.close()
            wav_buf.close()
            if audio is not None: del audio
            if decoded_audio is not None: del decoded_audio

    @staticmethod
    def encode_decode_g722(input_file, in_format):
        audio = None
        decoded_audio = None
        enc_buf = BytesIO()
        wav_buf = BytesIO()
        try:
            audio = AudioSegment.from_file(input_file, format=in_format)
            audio.export(enc_buf, format="g722", bitrate=f"{64}k")

            enc_buf.seek(0)
            decoded_audio = AudioSegment.from_file(enc_buf, format="g722")

            del audio
            audio = None

            decoded_audio.export(wav_buf, format="wav")
            wav_buf.seek(0)
            data, sr = soundfile.read(wav_buf)
            tensor = torch.from_numpy(data).float()
            return tensor, sr
        finally:
            enc_buf.close()
            wav_buf.close()
            if audio is not None: del audio
            if decoded_audio is not None: del decoded_audio

    @staticmethod
    def encode_decode_gsm(input_file, in_format):
        audio = None
        decoded_audio = None
        enc_buf = BytesIO()
        wav_buf = BytesIO()
        try:
            audio = AudioSegment.from_file(input_file, format=in_format)
            audio = audio.set_frame_rate(8000)
            audio.export(enc_buf, format="gsm", bitrate=f"{13}k")

            enc_buf.seek(0)
            decoded_audio = AudioSegment.from_file(enc_buf, codec="GSM", format="gsm")

            del audio
            audio = None

            decoded_audio.export(wav_buf, format="wav")
            wav_buf.seek(0)
            data, _ = soundfile.read(wav_buf)
            tensor = torch.from_numpy(data).float()

            resampler = torchaudio.transforms.Resample(8000, 16000)
            return resampler(tensor), 16000
        finally:
            enc_buf.close()
            wav_buf.close()
            if audio is not None: del audio
            if decoded_audio is not None: del decoded_audio

    @staticmethod
    def encode_decode_alaw(input_file, in_format):
        audio = None
        decoded_audio = None
        enc_buf = BytesIO()
        wav_buf = BytesIO()
        try:
            audio = AudioSegment.from_file(input_file, format=in_format)
            audio = audio.set_frame_rate(8000)
            audio.export(enc_buf, format="alaw", bitrate=f"{64}k")

            enc_buf.seek(0)
            decoded_audio = AudioSegment.from_file(enc_buf, format="alaw")

            del audio
            audio = None

            decoded_audio.export(wav_buf, format="wav")
            wav_buf.seek(0)
            data, _ = soundfile.read(wav_buf)
            tensor = torch.from_numpy(data).float()

            resampler = torchaudio.transforms.Resample(8000, 16000)
            return resampler(tensor), 16000
        finally:
            enc_buf.close()
            wav_buf.close()
            if audio is not None: del audio
            if decoded_audio is not None: del decoded_audio

    @staticmethod
    def encode_decode_amr(input_file, in_format):
        bitrate = random.uniform(6.6, 23.05)
        audio = None
        decoded_audio = None
        enc_buf = BytesIO()
        wav_buf = BytesIO()
        try:
            audio = AudioSegment.from_file(input_file, format=in_format)
            audio = audio.set_frame_rate(8000)
            audio.export(enc_buf, format="amr", bitrate=f"{bitrate}k")

            enc_buf.seek(0)
            decoded_audio = AudioSegment.from_file(enc_buf, format="amr")
            decoded_audio = decoded_audio.set_frame_rate(16000)

            del audio
            audio = None

            decoded_audio.export(wav_buf, format="wav")
            wav_buf.seek(0)
            data, sr = soundfile.read(wav_buf)
            tensor = torch.from_numpy(data).float()
            return tensor, sr
        finally:
            enc_buf.close()
            wav_buf.close()
            if audio is not None: del audio
            if decoded_audio is not None: del decoded_audio

    @staticmethod
    def encode_decode_mp3(input_file, in_format):
        bitrate = random.uniform(45, 256)
        audio = None
        decoded_audio = None
        enc_buf = BytesIO()
        wav_buf = BytesIO()
        try:
            audio = AudioSegment.from_file(input_file, format=in_format)
            audio = audio.set_frame_rate(16000)

            audio.export(enc_buf, format="mp3", bitrate=f"{int(bitrate)}k")

            enc_buf.seek(0)
            decoded_audio = AudioSegment.from_file(enc_buf, format="mp3")
            decoded_audio = decoded_audio.set_frame_rate(16000)

            del audio
            audio = None

            decoded_audio.export(wav_buf, format="wav")
            wav_buf.seek(0)
            data, sr = soundfile.read(wav_buf)
            tensor = torch.from_numpy(data).float()
            return tensor, sr
        finally:
            enc_buf.close()
            wav_buf.close()
            if audio is not None: del audio
            if decoded_audio is not None: del decoded_audio

    @staticmethod
    def encode_decode_opus_8khz(input_file, in_format):
        bitrate = random.uniform(4.0, 20.0)  # Random bitrate within range
        audio = None
        decoded_audio = None
        enc_buf = BytesIO()
        wav_buf = BytesIO()
        try:
            audio = AudioSegment.from_file(input_file, format=in_format)
            audio = audio.set_frame_rate(8000)
            audio.export(enc_buf, format="opus", bitrate=f"{bitrate}k")

            enc_buf.seek(0)
            decoded_audio = AudioSegment.from_file(enc_buf, codec="opus")
            decoded_audio = decoded_audio.set_frame_rate(16000)

            del audio
            audio = None

            decoded_audio.export(wav_buf, format="wav")
            wav_buf.seek(0)
            data, sr = soundfile.read(wav_buf)
            tensor = torch.from_numpy(data).float()
            return tensor, sr
        finally:
            enc_buf.close()
            wav_buf.close()
            if audio is not None: del audio
            if decoded_audio is not None: del decoded_audio

    @staticmethod
    def encode_decode_speex_8khz(input_file, in_format):
        bitrate = random.uniform(3.95, 24.60)
        audio = None
        decoded_audio = None
        enc_buf = BytesIO()
        wav_buf = BytesIO()
        try:
            audio = AudioSegment.from_file(input_file, format=in_format)
            audio = audio.set_frame_rate(8000)
            audio.export(enc_buf, format="spx", bitrate=f"{bitrate}k")

            enc_buf.seek(0)
            decoded_audio = AudioSegment.from_file(enc_buf, codec="speex")
            decoded_audio = decoded_audio.set_frame_rate(16000)

            del audio
            audio = None

            decoded_audio.export(wav_buf, format="wav")
            wav_buf.seek(0)
            data, sr = soundfile.read(wav_buf)
            tensor = torch.from_numpy(data).float()
            return tensor, sr
        finally:
            enc_buf.close()
            wav_buf.close()
            if audio is not None: del audio
            if decoded_audio is not None: del decoded_audio
