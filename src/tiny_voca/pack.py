"""Resumable, indexed snapshots of compact Tyci training inputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import fcntl
import hashlib
from itertools import islice
import json
import mmap
import os
from pathlib import Path
import shutil
import struct
import zlib

import numpy as np
import torch

from .audio import OpusFallbackCache, PreparedWave, _opus_stream, read_wave
from .compact import _compact_raw, compact_audio
from .config import Config
from .data import AnnotatedDataset
from .journal import atomic_json

# Byte offset, record bytes, frames, tokens, speaker, feature element bytes,
# packet count (zero for preconverted fallback audio), gain, decoded frames,
# pre-skip, end granule and CRC of the payload.
INDEX = struct.Struct("<Q6Ii4I")
INTERVAL = 2048


def identity(dataset):
    return dict(format=1, manifest=dataset.fingerprint, config=dataset.config.fingerprint,
                annotation=dataset.annotation, count=len(dataset))


def encode(dataset, index):
    from opus_gpu._ogg import read_stream

    row, c = dataset.rows[index], dataset.config
    path = (dataset.root / row["path"]).resolve()
    if not path.is_relative_to(dataset.root) or path.suffix != ".npy":
        raise ValueError(f"expected a compact feature under {dataset.root}: {path}")
    frames = row["frames"]
    raw = _compact_raw(path, frames).numpy()
    if raw.shape != (frames, 3) or not np.isfinite(raw).all():
        raise ValueError(f"invalid prosody: {path}")
    tokens = np.asarray([row[k] for k in ("tokens", "stress", "durations")], dtype="<i8")
    audio = Path(row["audio_path"])
    try:
        stream = read_stream(audio)
    except ValueError:
        stream = None
    if stream is None or stream.channels != 1:
        wave = read_wave(audio, c)
        if not np.isfinite(wave).all():
            raise ValueError(f"invalid fallback audio: {audio}")
        samples = len(wave)
        opus = (0, 0, 0, 0, 0)
        data = wave.astype("<f4", copy=False).tobytes()
    else:
        samples = (stream.end - stream.skip + 1) // 2
        opus = (len(stream.packet_sizes), stream.gain, stream.frames, stream.skip, stream.end)
        data = stream.packet_sizes.astype("<u4", copy=False).tobytes() + stream.data
    if not 0 <= frames * c.hop - samples < c.hop:
        raise ValueError(f"source audio length changed: {audio}")
    payload = tokens.tobytes() + raw.tobytes() + data
    fields = (len(payload), frames, tokens.shape[1], c.speakers.index(row["speaker"]),
              raw.itemsize, *opus, zlib.crc32(payload))
    return fields, payload


def build(dataset, output, resume=False, workers=4, reserve_bytes=0):
    if dataset.config.sample_rate != 24000 or workers < 1:
        raise ValueError("packing requires 24 kHz targets and positive workers")
    output.mkdir(parents=True, exist_ok=True)
    metadata = output / "pack.json"
    files = [output / name for name in ("records.bin", "index.bin")]
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        key = identity(dataset)
        if metadata.exists():
            state = json.loads(metadata.read_text())
            if not resume or state["source"] != key:
                raise ValueError("existing pack requires --resume and the same manifest/config")
            if state["complete"]:
                PackedInputs(output, dataset)
                print("Pack already complete", flush=True)
                return
        else:
            if any(p.exists() for p in files):
                raise FileExistsError("unrecognized pack files, choose another directory")
            state = dict(source=key, written=0, size=0, fallback=0, complete=False,
                         index_sha256=hashlib.sha256().hexdigest())
            atomic_json(metadata, state)
        with files[0].open("a+b") as data, files[1].open("a+b") as offsets, ThreadPoolExecutor(workers) as pool:
            for file, size in zip((data, offsets), (state["size"], state["written"] * INDEX.size)):
                if file.tell() < size:
                    raise ValueError(f"truncated pack: {file.name}")
                file.truncate(size)
                file.seek(size)
            offsets.seek(0)
            digest = hashlib.sha256(offsets.read())
            if digest.hexdigest() != state["index_sha256"]:
                raise ValueError("corrupt pack index")
            for start in range(state["written"], len(dataset), INTERVAL):
                end = min(start + INTERVAL, len(dataset))
                reserve_left = shutil.disk_usage(output).free - reserve_bytes
                for fields, payload in pool.map(lambda i: encode(dataset, i), range(start, end)):
                    reserve_left -= len(payload) + INDEX.size + 8
                    if reserve_bytes and reserve_left < 0:
                        raise OSError("pack stopped to preserve disk reserve, free space and rerun with --resume")
                    data.write(bytes(-data.tell() % 8))  # align the next int64 token array
                    entry = INDEX.pack(data.tell(), *fields)
                    offsets.write(entry)
                    digest.update(entry)
                    data.write(payload)
                    state["fallback"] += int(fields[5] == 0)
                for file in (data, offsets):
                    file.flush()
                    os.fsync(file.fileno())
                state.update(written=end, size=data.tell(), complete=end == len(dataset), index_sha256=digest.hexdigest())
                atomic_json(metadata, state)
                print(f"{end}/{len(dataset)}, {data.tell()/2**30:.2f} GiB, fallback {state['fallback']}", flush=True)


class PackedInputs:
    """Map the same immutable snapshot in each rank. Only padded batches need copies."""

    def __init__(self, path, dataset):
        state = json.loads((path / "pack.json").read_text())
        if not state["complete"] or state["written"] != len(dataset) or state["source"] != identity(dataset):
            raise ValueError("incomplete or incompatible training pack")
        self.dataset = dataset
        self.config = dataset.config
        self.voiced = dataset.voiced_vowels
        self.index = (path / "index.bin").read_bytes()
        if hashlib.sha256(self.index).hexdigest() != state["index_sha256"]:
            raise ValueError("corrupt pack index")
        with (path / "records.bin").open("rb") as file:
            if len(self.index) != INDEX.size * len(dataset) or file.seek(0, 2) != state["size"]:
                raise ValueError("truncated training pack")
            self.records = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY)

    def token_count(self, i):
        return INDEX.unpack_from(self.index, i * INDEX.size)[3]

    def is_opus(self, i):
        return INDEX.unpack_from(self.index, i * INDEX.size)[6] != 0

    def _record(self, i):
        offset, size, frames, n, speaker, width, packets, gain, total, skip, end, crc = INDEX.unpack_from(
            self.index, i * INDEX.size)
        data = memoryview(self.records)[offset:offset + size]
        if len(data) != size or zlib.crc32(data) != crc:
            raise ValueError(f"corrupt packed record {i}")
        start = 24 * n + frames * 3 * width
        if packets:
            from opus_gpu._ogg import Stream
            sizes = np.frombuffer(data, "<u4", count=packets, offset=start)
            payload = data[start + packets * 4:]
            if not 0 <= skip < end <= total or sizes.sum() != len(payload):
                raise ValueError(f"invalid Opus packet table at {i}")
            return Stream(payload, sizes, 1, gain, total, skip, end)
        return PreparedWave(np.frombuffer(data, "<f4", offset=start))

    def item(self, i, pcm):
        offset, _, frames, n, speaker, width, *_ = INDEX.unpack_from(self.index, i * INDEX.size)
        if pcm is None:
            pcm = self._record(i)
        seq = np.frombuffer(self.records, "<i8", count=3*n, offset=offset).reshape(3, n)
        tracks = np.frombuffer(self.records, f"<f{width}", count=3*frames, offset=offset+24*n)
        row = dict(frames=frames, audio_path=f"packed row {i}")
        return dict(tokens=torch.from_numpy(seq[0]), stress=torch.from_numpy(seq[1]),
                    durations=torch.from_numpy(seq[2]), speaker=speaker, cuda_prosody=self.voiced,
                    prosody=torch.from_numpy(tracks.reshape(frames, 3)), mel_config=self.config,
                    **compact_audio(row, self.config, pcm, defer_resample=True))

    def decode(self, device, requests, batch_size, resident_queue):
        import cupy
        from opus_gpu._cuda import decode_group

        with cupy.cuda.Device(device), _opus_stream(device):
            yield from self._decode_groups(requests, batch_size, resident_queue, decode_group)

    def _decode_groups(self, requests, batch_size, resident_queue, decode_group):
        from .resident_opus import GroupReader

        reader = GroupReader(resident_queue) if resident_queue is not None else None
        # The sampler stays on this thread. Fault in the next group while CUDA decodes.
        with ThreadPoolExecutor(1) as pool:
            def submit():
                group = list(islice(requests, batch_size))
                return group, pool.submit(lambda: [self._record(i) for _, i in group])

            group, future = submit()
            while group:
                streams = future.result()
                following = submit()
                indices = [i for _, i in group]
                # Rare packet-level failures may survive Ogg validation. Keep
                # already emitted clips and only retry the remaining suffix.
                while group:
                    decoded = decode_group(streams, indices, output="cupy" if reader else "numpy")
                    done = 0
                    try:
                        for (destination, i), pcm in zip(group, decoded, strict=True):
                            destination[i] = reader.take(pcm) if reader else pcm
                            done += 1
                            yield
                        break
                    except ValueError as exc:
                        bad = next((i for i in indices[done:] if str(exc).startswith(f"{i}: libopus error")), None)
                        if bad is None:
                            raise
                        path = Path(self.dataset.rows[bad]["audio_path"])
                        cache = OpusFallbackCache(self.dataset.root, self.config)
                        with closing(cache.connect()) as db:
                            wave = cache.recover(db, path, exc)
                        keep = []
                        for pos in range(done, len(indices)):
                            if indices[pos] == bad:
                                group[pos][0][bad] = wave
                            else:
                                keep.append(pos)
                        group = [group[pos] for pos in keep]
                        streams = [streams[pos] for pos in keep]
                        indices = [indices[pos] for pos in keep]
                        yield
                group, future = following


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--reserve-gib", type=int, default=0, help="Stop packing before consuming this much free space")
    parser.add_argument("--estimate", action="store_true")
    args = parser.parse_args()
    if args.reserve_gib < 0:
        parser.error("--reserve-gib must be nonnegative")
    c = Config.from_dict(json.loads(args.config.read_text()))
    dataset = AnnotatedDataset(args.train, c, cache=False, cuda_prosody=True)
    if args.estimate:
        sample = range(0, len(dataset), max(1, len(dataset)//512))
        size = sum(INDEX.size + len(encode(dataset, i)[1]) for i in sample) * len(dataset) / len(sample)
        root = next(p for p in (args.output, *args.output.parents) if p.exists())
        print(f"Estimated total {size/2**30:.2f} GiB, free {shutil.disk_usage(root).free/2**30:.2f} GiB")
        return
    build(dataset, args.output, args.resume, args.workers, args.reserve_gib * 2**30)


if __name__ == "__main__":
    main()
