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


def decode_opus(device, paths, batch_size):
    import cupy
    from opus_gpu import decode_many
    with cupy.cuda.Device(device):
        remaining = paths
        fallback = set()
        while remaining:
            try:
                decoded = dict(decode_many(remaining, backend="cuda", output="numpy",
                                           workers=1, batch_size=batch_size))
                break
            except ValueError as error:
                # read_stream prefixes parser errors with the offending path.
                bad = next((p for p in remaining if str(error).startswith(f"{p}: ")), None)
                if bad is None:
                    raise
                print(f"Opus CUDA: {error}; retrying this clip with soundfile", flush=True)
                fallback.add(bad)
                remaining = [p for p in remaining if p != bad]
        else:
            decoded = {}
        return [(p, None if p in fallback else decoded[p]) for p in paths]
