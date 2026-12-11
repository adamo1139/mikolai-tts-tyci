"""Reconstruct compact acoustic targets from their original recordings."""
from functools import lru_cache

import numpy as np
import torch
from .fft_trace import fft_range
import torch.nn.functional as F

from .audio import PreparedWave, read_wave, convert_wave


def load_prosody(path):
    if path.suffix == ".npy":
        return torch.from_numpy(np.load(path, allow_pickle=False).astype(np.float32))
    return torch.load(path, map_location="cpu", weights_only=True)["prosody"]


def load_features(path, row, config, pcm=None):
    if path.suffix != ".npy":
        return torch.load(path, map_location="cpu", weights_only=True)
    if pcm is None:
        samples = read_wave(row["audio_path"], config)
    elif isinstance(pcm, PreparedWave):
        samples = pcm.samples
    else:
        samples = convert_wave(pcm.astype(np.float32) / 32768, 48000, config)
    wave = torch.from_numpy(samples)
    padding = row["frames"] * config.hop - wave.numel()
    if not 0 <= padding < config.hop:
        raise ValueError(f"source audio length changed: {row['audio_path']}")
    return {"wave": F.pad(wave, (0, padding)), "prosody": load_prosody(path)}


@lru_cache(maxsize=16)
def _mel_kernels(sr, fft, bands, device):
    import librosa
    filters = librosa.filters.mel(sr=sr, n_fft=fft, n_mels=bands)
    return torch.hann_window(fft, device=device), torch.from_numpy(filters).to(device)


def batch_mel(wave, config):
    window, filters = _mel_kernels(config.sample_rate, config.n_fft, config.n_mels, wave.device)
    with fft_range("batch_mel/stft", wave, config.n_fft, config.hop):
        spectrum = torch.stft(wave.float(), config.n_fft, config.hop, window=window,
                              center=True, pad_mode="constant", return_complex=True)
    power = spectrum[:, :, :-1].abs().square()
    return (filters @ power).clamp_min(1e-5).log().transpose(1, 2)
