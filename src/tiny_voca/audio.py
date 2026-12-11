from contextlib import closing
from dataclasses import dataclass
from functools import lru_cache
import math
import sqlite3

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


@dataclass
class PreparedWave:
    samples: np.ndarray


class OpusFallbackCache:
    """Share only rejected clips across ranks and restarts, at the model sample rate."""

    def __init__(self, root, config):
        self.path = root / f"opus-fallback-v1-{config.sample_rate}.sqlite3"
        self.config = config
        with closing(self.connect()) as db:
            db.execute("CREATE TABLE IF NOT EXISTS clips "
                       "(path TEXT PRIMARY KEY, size INTEGER, mtime INTEGER, samples BLOB NOT NULL)")

    def connect(self):
        return sqlite3.connect(self.path, timeout=60)

    @staticmethod
    def unpack(row, stat):
        if row and row[:2] == (stat.st_size, stat.st_mtime_ns):
            return PreparedWave(np.frombuffer(row[2], dtype="<f4").copy())

    def lookup(self, db, paths):
        hits = {}
        for start in range(0, len(paths), 256):
            chunk = {str(p): p for p in paths[start:start + 256]}
            marks = ",".join("?" for _ in chunk)
            for name, *row in db.execute(f"SELECT path,size,mtime,samples FROM clips WHERE path IN ({marks})", tuple(chunk)):
                p = chunk[name]
                wave = self.unpack(tuple(row), p.stat())
                if wave is not None:
                    hits[p] = wave
        return hits

    def recover(self, db, path, error):
        with db:
            db.execute("BEGIN IMMEDIATE")
            wave = self.lookup(db, [path]).get(path)
            if wave is None:
                stat = path.stat()
                samples = read_wave(path, self.config)
                db.execute("INSERT OR REPLACE INTO clips VALUES (?, ?, ?, ?)",
                           (str(path), stat.st_size, stat.st_mtime_ns, samples.astype("<f4", copy=False).tobytes()))
                wave = PreparedWave(samples)
                print(f"Opus CUDA: {error}; cached soundfile waveform", flush=True)
        return wave


@lru_cache(maxsize=None)
def _opus_stream(device):
    import cupy
    with cupy.cuda.Device(device):
        return cupy.cuda.Stream(non_blocking=True)


def decode_opus(device, paths, batch_size, cache, *, checked=False):
    import cupy
    from opus_gpu import decode_many
    with closing(cache.connect()) as db, cupy.cuda.Device(device), _opus_stream(device):
        decoded = {} if checked else cache.lookup(db, paths)
        remaining = [p for p in paths if p not in decoded]
        while remaining:
            try:
                # Share a short tail with the preceding batch (e.g. 257 -> 129 + 128).
                batches = math.ceil(len(remaining) / batch_size)
                base, extra = divmod(len(remaining), batches)
                offset = 0
                for i in range(batches):
                    end = offset + base + (i < extra)
                    decoded.update(decode_many(remaining[offset:end], backend="cuda", output="numpy",
                                               workers=1, batch_size=batch_size))
                    offset = end
                break
            except ValueError as error:
                bad = next((p for p in remaining if str(error).startswith(f"{p}: ")), None)
                if bad is None:
                    raise
                decoded[bad] = cache.recover(db, bad, error)
                remaining = [p for p in remaining if p not in decoded]
        return [(p, decoded[p]) for p in paths]
