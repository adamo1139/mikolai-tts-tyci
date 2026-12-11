"""Reconstruct compact acoustic targets from their original recordings."""
from functools import lru_cache

import numpy as np
import torch
from .fft_blocks import centered_stft
import torch.nn.functional as F

from .resident_opus import PCMView
from .audio import PreparedWave, read_wave, convert_wave


def load_prosody(path):
    if path.suffix == ".npy":
        return torch.from_numpy(np.load(path, allow_pickle=False).astype(np.float32))
    return torch.load(path, map_location="cpu", weights_only=True)["prosody"]


def load_features(path, row, config, pcm=None, *, defer_resample=False):
    if path.suffix != ".npy":
        return torch.load(path, map_location="cpu", weights_only=True)
    audio = compact_audio(row, config, pcm, defer_resample=defer_resample)
    return {**audio, "prosody": load_prosody(path)}


def compact_audio(row, config, pcm, *, defer_resample):
    if isinstance(pcm, PCMView):
        wave = pcm
        key, samples = "pcm48", (pcm.length + 1) // 2
    elif (defer_resample and config.sample_rate == 24000 and isinstance(pcm, np.ndarray)
            and pcm.dtype == np.int16 and (pcm.ndim == 1 or (pcm.ndim == 2 and pcm.shape[1] == 1))):
        # A decoder slice can own a much larger shared group. Cache just this clip.
        wave = torch.from_numpy(pcm.reshape(-1).copy())
        key, samples = "pcm48", (wave.numel() + 1) // 2
    else:
        if pcm is None:
            data = read_wave(row["audio_path"], config)
        elif isinstance(pcm, PreparedWave):
            data = pcm.samples
        else:
            data = convert_wave(pcm.astype(np.float32) / 32768, 48000, config)
        wave = torch.from_numpy(data)
        key, samples = "wave", wave.numel()
    padding = row["frames"] * config.hop - samples
    if not 0 <= padding < config.hop:
        raise ValueError(f"source audio length changed: {row['audio_path']}")
    if key == "wave" and padding:
        wave = F.pad(wave, (0, padding))
    return {key: wave}


@lru_cache(maxsize=16)
def _mel_kernels(sr, fft, bands, device):
    import librosa
    filters = librosa.filters.mel(sr=sr, n_fft=fft, n_mels=bands)
    return torch.hann_window(fft, device=device), torch.from_numpy(filters).to(device)


def batch_mel(wave, config):
    window, filters = _mel_kernels(config.sample_rate, config.n_fft, config.n_mels, wave.device)
    spectrum = centered_stft(wave.float(), config.n_fft, config.hop, window, "batch_mel/stft", drop_last=True)
    power = spectrum.abs().square()
    return (filters @ power).clamp_min(1e-5).log().transpose(1, 2)
