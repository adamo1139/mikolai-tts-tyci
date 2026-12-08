"""Reconstruct compact acoustic targets from their original recordings."""
from functools import lru_cache

import math
import soundfile as sf
import numpy as np
import torch
import torch.nn.functional as F

def read_wave(audio, config, convert=True):
    """Decode one recording and optionally convert it to the model sample rate."""
    wave, sr = sf.read(audio, dtype="float32")
    if convert:
        if wave.ndim == 2:
            wave = wave.mean(axis=1)
        if sr != config.sample_rate:
            from scipy.signal import resample_poly
            divisor = math.gcd(sr, config.sample_rate)
            wave = resample_poly(wave, config.sample_rate // divisor, sr // divisor)
        # Match the bounded PCM signal used by the source corpus (Opus may overshoot).
        wave = np.clip(wave, -1.0, 1.0)
    elif sr != config.sample_rate:
        raise ValueError(f"expected {config.sample_rate} Hz; got {sr}. Resample explicitly before preparation")
    return wave


def load_prosody(path):
    if path.suffix == ".npy":
        return torch.from_numpy(np.load(path, allow_pickle=False).astype(np.float32))
    return torch.load(path, map_location="cpu", weights_only=True)["prosody"]


def load_features(path, row, config):
    if path.suffix != ".npy":
        return torch.load(path, map_location="cpu", weights_only=True)
    wave = torch.from_numpy(read_wave(row["audio_path"], config))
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
    spectrum = torch.stft(wave.float(), config.n_fft, config.hop, window=window,
                          center=True, pad_mode="constant", return_complex=True)
    power = spectrum[:, :, :-1].abs().square()
    return (filters @ power).clamp_min(1e-5).log().transpose(1, 2)
