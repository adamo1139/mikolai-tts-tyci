import math

import numpy as np
import soundfile as sf


def read_wave(audio, config, convert=True):
    """Decode one recording and optionally convert it to the model sample rate."""
    wave, sr = sf.read(audio, dtype="float32")
    if convert:
        return convert_wave(wave, sr, config)
    if sr != config.sample_rate:
        raise ValueError(f"expected {config.sample_rate} Hz; got {sr}. Resample explicitly before preparation")
    return wave


def convert_wave(wave, sr, config):
    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    if sr != config.sample_rate:
        from scipy.signal import resample_poly
        divisor = math.gcd(sr, config.sample_rate)
        wave = resample_poly(wave, config.sample_rate // divisor, sr // divisor)
    # Match the bounded PCM signal used by the source corpus (Opus may overshoot).
    wave = np.clip(wave, -1.0, 1.0)
    return wave
