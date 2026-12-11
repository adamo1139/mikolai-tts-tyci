from collections import deque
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


def stream_opus(device, requests, cache, db, batch_size, workers, resident_queue=None):
    """Fill destination dictionaries as decode_many consumes its lazy input."""
    import cupy
    from opus_gpu import decode_many

    reader = None
    if resident_queue is not None:
        from .resident_opus import GroupReader
        reader = GroupReader(resident_queue)
    pending = deque()

    def paths():
        # A failed Ogg may have invalidated both the current and prefetched group.
        for _, path in list(pending):
            yield path
        for destination, path in requests:
            pending.append((destination, path))
            yield path

    with cupy.cuda.Device(device), _opus_stream(device):
        while True:
            try:
                for path, pcm in decode_many(paths(), backend="cuda", output="cupy" if reader else "numpy",
                                             workers=workers, batch_size=batch_size):
                    destination, expected = pending.popleft()
                    if path != expected:
                        raise RuntimeError(f"Opus decoder returned {path} while expecting {expected}")
                    destination[path] = reader.take(pcm) if reader else pcm
                    yield
                return
            except ValueError as error:
                bad = next((p for _, p in pending if str(error).startswith(f"{p}: ")), None)
                if bad is None:
                    raise
                wave = cache.recover(db, bad, error) if cache is not None else None
                retry = deque()
                for destination, path in pending:
                    if path == bad:
                        destination[path] = wave
                    else:
                        retry.append((destination, path))
                pending = retry
                yield


def decode_opus(device, paths, batch_size):
    """Offline preparation passes undecodable paths to its soundfile worker."""
    decoded = {}
    requests = ((decoded, path) for path in paths)
    for _ in stream_opus(device, requests, None, None, batch_size, workers=1):
        pass
    return [(path, decoded[path]) for path in paths]
