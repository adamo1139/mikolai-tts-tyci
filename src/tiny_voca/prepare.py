"""Cloud-only ACOUSTIC feature preparation from local JSONL or HF-style Parquet shards.

Stores the waveform, log-mel, pitch/voicing and energy of each recording. It
does not tokenize text: phoneme tokens and durations are a separate, versioned
annotation layer (``tiny_voca.annotate``), so a front-end or aligner change
never forces this expensive step to run again.

No network access: use the HF CLI separately to obtain a pinned dataset snapshot.
"""

import argparse
from contextlib import nullcontext
import collections
import csv
import concurrent.futures
from concurrent.futures.process import BrokenProcessPool
import multiprocessing
import fcntl
import hashlib
import io
import json
import math
import os
import time
from pathlib import Path
import numpy as np
from unittest.mock import patch
from .audio import read_wave, convert_wave
from .config import Config
from .journal import append, atomic_json, file_hash, json_safe, recover

MIN_FRAMES = 32


def records(source):
    if source.suffix == ".csv":
        with source.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream)
            if not {"filename", "whisper_phonemes"} <= set(rows.fieldnames or []):
                raise ValueError(f"{source}: expected BlueTTS columns filename and whisper_phonemes")
            for row in rows:
                yield {"id": row["filename"], "audio": row["filename"],
                       "text": row["whisper_phonemes"], "voice_id": "poziomka"}
    elif source.suffix == ".jsonl":
        with source.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as error:
                        yield {"_input_error":str(error)}
    elif source.suffix == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(source).iter_batches(batch_size=16):
            yield from batch.to_pylist()
    else:
        raise ValueError("input must be .csv, .jsonl or .parquet")


def _numpy_localmin(x, *, axis=0):
    """Match librosa's trough rule, including ties and the trailing edge."""
    x = np.moveaxis(x, axis, -1)
    result = np.zeros(x.shape, dtype=bool)
    result[..., 1:-1] = (x[..., 1:-1] < x[..., :-2]) & (x[..., 1:-1] <= x[..., 2:])
    if x.shape[-1] > 1:
        result[..., -1] = x[..., -1] < x[..., -2]
    return np.moveaxis(result, -1, axis)


def extract(wave, config, prosody_only=False, cuda_viterbi=False):
    import librosa
    c = config
    if wave.ndim != 1 or not np.isfinite(wave).all() or not wave.size:
        raise ValueError("expected finite mono audio")
    frames = math.ceil(len(wave)/c.hop)
    if frames < 1:
        raise ValueError("empty audio")
    if np.max(np.abs(wave)) > 1.01 or np.sqrt(np.mean(wave**2)) < 1e-5:
        raise ValueError("audio is clipped/out of range or effectively silent")
    wave = np.pad(wave, (0, frames*c.hop-len(wave))).astype(np.float32)
    # pYIN passes strided frames to a Numba gufunc that segfaults on rigga.
    # Preparation runs one extraction at a time per worker process.
    tracker = nullcontext()
    if cuda_viterbi:
        from .pyin_cuda import viterbi
        tracker = patch.object(librosa.sequence, "viterbi", viterbi)
    with patch.object(librosa.util, "localmin", _numpy_localmin), tracker:
        f0, voiced, _ = librosa.pyin(wave, fmin=c.f0_min, fmax=c.f0_max, sr=c.sample_rate,
                                     frame_length=c.n_fft, hop_length=c.hop, center=True, pad_mode="constant")
    f0, voiced = f0[:frames], voiced[:frames]
    pitch = np.where(voiced, np.log(np.maximum(np.nan_to_num(f0, nan=200.0), 1)/200.0), 0)
    rms = librosa.feature.rms(y=wave, frame_length=c.n_fft, hop_length=c.hop, center=True, pad_mode="constant")[0, :frames]
    prosody = np.stack((pitch, voiced.astype(np.float32), np.log(np.maximum(rms, 1e-5))), axis=-1)
    if prosody_only:
        return prosody
    spectrum = librosa.stft(wave, n_fft=c.n_fft, hop_length=c.hop, center=True, pad_mode="constant")[:, :frames]
    filters = librosa.filters.mel(sr=c.sample_rate, n_fft=c.n_fft, n_mels=c.n_mels)
    mel = np.log(np.maximum(filters @ np.abs(spectrum)**2, 1e-5)).T
    import torch
    return {"wave": torch.from_numpy(wave), "mel": torch.from_numpy(mel.astype(np.float32)),
            "prosody": torch.from_numpy(prosody.astype(np.float32))}


def _quiet_worker(compact, pitch_devices):
    if pitch_devices:
        import cupy
        cupy.cuda.Device(pitch_devices.get()).use()
    if not compact:
        import torch
        torch.set_num_threads(1)


def _prepare_one(audio, config, speaker_index, target, convert=False, compact=False, cuda_viterbi=False):
    if isinstance(audio, np.ndarray):
        wave = convert_wave(audio.astype(np.float32) / 32768, 48000, config)
    else:
        wave = read_wave(audio, config, convert)
    frames = math.ceil(len(wave)/config.hop)
    if not MIN_FRAMES <= frames <= config.max_frames:
        raise ValueError("audio duration outside admission limits")
    sample = extract(wave, config, prosody_only=True, cuda_viterbi=cuda_viterbi) if compact else extract(wave, config)
    temporary = target.with_name(target.name+".tmp")
    with temporary.open("wb") as stream:
        if compact:
            np.save(stream, sample.astype(np.float16), allow_pickle=False)
        else:
            import torch
            torch.save({**sample, "speaker": speaker_index}, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, target)
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--speaker-column", default="voice_id")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--compact", action="store_true", help="CSV/Opus: store only FP16 prosody and read original audio on demand")
    parser.add_argument("--resume", action="store_true", help="Skip durably accepted/rejected records from these same inputs")
    parser.add_argument("--opus-cuda", action="store_true", help="Batch-decode Ogg Opus on visible GPUs")
    parser.add_argument("--decode-batch", type=int, default=256, help="Opus files per GPU launch")
    parser.add_argument("--pyin-cuda", action="store_true", help="Run the pYIN Viterbi search on the decode GPUs")
    parser.add_argument("--decode-gpus", type=int, default=1, help="Number of visible GPUs to decode concurrently")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="Processes for the DSP (1: all in this process)")
    args = parser.parse_args()
    c = Config.from_dict(json.loads(args.config.read_text())) if args.config else Config()
    args.output.mkdir(parents=True, exist_ok=True)
    # Lock is held through completion or an exception. Different splits may run separately.
    with (args.output/(args.split+".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare_split(args, c)


def prepare_split(args, c):
    manifest = args.output / (args.split+".jsonl")
    rejects = args.output / (args.split+".rejected.jsonl")
    metadata_path = args.output/(args.split+".preparation.json")
    identity = {"acoustic":c.acoustic_fingerprint,
                "sources":[{"path":str(p.resolve()), "sha256":file_hash(p)} for p in args.inputs],
                "text_column":args.text_column, "speaker_column":args.speaker_column, "speakers":list(c.speakers),
                # Admission limits affect which rows finish as rejects, not tensor contents.
                "admission":{"max_frames":c.max_frames, "min_frames":MIN_FRAMES}}
    compact = getattr(args, "compact", False)
    if compact:
        if any(p.suffix != ".csv" for p in args.inputs):
            raise ValueError("--compact requires CSV manifests pointing to audio files")
        identity["storage"] = "opus-prosody-f16-v1"
    if metadata_path.exists():
        if not args.resume:
            raise FileExistsError("preparation exists; use --resume or a new directory")
        if json.loads(metadata_path.read_text())["identity"] != identity:
            raise ValueError("resume inputs, feature schema or admission limits changed")
    elif manifest.exists() or rejects.exists():
        raise ValueError("manifest has no compatible preparation metadata; use a new directory")
    feature_schema = args.output/"features.json"
    if feature_schema.exists() and json.loads(feature_schema.read_text())["fingerprint"] != c.acoustic_fingerprint:
        raise ValueError("feature schema differs from other splits in this directory")
    atomic_json(feature_schema, {"fingerprint":c.acoustic_fingerprint, "fields":c.acoustic_config})
    atomic_json(metadata_path, {"identity":identity, "complete":False})
    feature_dir = args.output / args.split
    feature_dir.mkdir(exist_ok=True)
    entries, rejected = recover(manifest), recover(rejects)
    incompatible_viterbi = "TypeError: viterbi() got an unexpected keyword argument 'transition_min_prob'"
    valid_rejections = [r for r in rejected if r["reason"] != incompatible_viterbi
                        and not r["reason"].startswith("BrokenProcessPool:")]
    if len(valid_rejections) != len(rejected):
        temporary = rejects.with_suffix(".jsonl.tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            for row in valid_rejections:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, rejects)
        print(f"Retrying {len(rejected) - len(valid_rejections)} interrupted or failed worker records", flush=True)
        rejected = valid_rejections
    done = {r["record_key"] for r in entries+rejected}
    seen = {r["id"] for r in entries}
    for entry in entries:
        if not (args.output/entry["path"]).is_file():
            raise ValueError(f"committed feature file is missing: {entry['path']}")
    accepted_count, rejected_count = len(entries), len(rejected)
    # The DSP (pYIN above all) runs in worker processes; results are journalled
    # in input order by this process, so the manifest is the same for any --workers.
    workers = getattr(args, "workers", 1)
    cuda_viterbi = getattr(args, "pyin_cuda", False)
    devices = getattr(args, "decode_gpus", 1)
    if cuda_viterbi and (not args.opus_cuda or workers < devices):
        raise ValueError("--pyin-cuda requires --opus-cuda and at least one worker per requested GPU")
    ctx = multiprocessing.get_context("spawn")
    pitch_devices = ctx.Queue() if cuda_viterbi and workers > 1 else None
    if pitch_devices:
        for index in range(workers):
            pitch_devices.put(index % devices)
    pool = concurrent.futures.ProcessPoolExecutor(
        workers, mp_context=ctx, initializer=_quiet_worker, initargs=(compact, pitch_devices)) if workers > 1 else None
    in_flight = collections.deque()

    window_start = time.monotonic()
    window_count = 0

    def report_progress():
        nonlocal window_start, window_count
        window_count += 1
        if window_count == 1000:
            now = time.monotonic()
            print(json.dumps({"split": args.split, "accepted": accepted_count, "rejected": rejected_count,
                              "files_per_s_last_1000": round(window_count / (now - window_start), 2)}), flush=True)
            window_start, window_count = now, 0

    def settle(item):
        nonlocal accepted_count, rejected_count
        record_key, identifier, source, entry, outcome = item
        try:
            frames = outcome.result() if pool else outcome()
        except (BrokenProcessPool, TypeError):
            raise
        except Exception as error:
            if cuda_viterbi and type(error).__module__.startswith(("cupy", "cuda")):
                raise
            append(rejected_stream, {"record_key":record_key, "id":str(identifier), "source":str(source), "reason":f"{type(error).__name__}: {error}"})
            rejected_count += 1
        else:
            # Journal write failures must abort, not masquerade as bad source rows.
            append(accepted_stream, {**entry, "frames":frames})
            accepted_count += 1

        report_progress()

    gpu_decode = getattr(args, "opus_cuda", False)
    if gpu_decode:
        import cupy
        from opus_gpu import decode_many
        if not compact or args.decode_batch < 1:
            raise ValueError("--opus-cuda requires --compact and a positive --decode-batch")
        visible = cupy.cuda.runtime.getDeviceCount()
        if not 1 <= devices <= visible:
            raise ValueError(f"--decode-gpus {devices} requested with {visible} CUDA devices visible")
        print(f"Opus CUDA: {devices} GPU(s), {args.decode_batch} clips per GPU, {workers} DSP workers total", flush=True)
        if cuda_viterbi:
            print("pYIN Viterbi: CUDA", flush=True)
    pending = []

    def decode_on_device(device, paths):
        with cupy.cuda.Device(device):
            remaining = paths
            fallback = set()
            while remaining:
                try:
                    decoded = dict(decode_many(remaining, backend="cuda", output="numpy",
                                               workers=1, batch_size=args.decode_batch))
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

    def dispatch():
        opus_paths = [job[0] for _, job in pending if gpu_decode and job[0].suffix.lower() in (".opus", ".ogg")]
        decoded = iter(())
        if opus_paths:
            launches = [decoders.submit(decode_on_device, device, opus_paths[start:start + args.decode_batch])
                        for device, start in enumerate(range(0, len(opus_paths), args.decode_batch))]
            decoded = (item for launch in launches for item in launch.result())
        for metadata, job in pending:
            if gpu_decode and job[0].suffix.lower() in (".opus", ".ogg"):
                path, pcm = next(decoded)
                if Path(path) != job[0]:
                    raise RuntimeError(f"Opus decoder returned {path}, expected {job[0]}")
                if pcm is not None:
                    job = (pcm, *job[1:])
            outcome = pool.submit(_prepare_one, *job) if pool else (lambda job=job: _prepare_one(*job))
            in_flight.append((*metadata, outcome))
            if len(in_flight) > 4 * workers or not pool:
                settle(in_flight.popleft())
        pending.clear()

    with (concurrent.futures.ThreadPoolExecutor(devices) if gpu_decode else nullcontext()) as decoders, \
            manifest.open("a", encoding="utf-8") as accepted_stream, rejects.open("a", encoding="utf-8") as rejected_stream:
        for source_index, source in enumerate(args.inputs):
            for index, row in enumerate(records(source)):
                record_key = f"{source_index}:{index}"
                if record_key in done:
                    continue
                identifier = None
                try:
                    if not isinstance(row, dict):
                        raise ValueError("row must be an object")
                    if "_input_error" in row:
                        raise ValueError(row["_input_error"])
                    identifier = row.get("id")
                    if not isinstance(identifier, str) or not identifier:
                        raise ValueError("row must have a stable nonempty string id")
                    if identifier in seen:
                        raise ValueError("duplicate id")
                    if row.get("split", args.split) != args.split:
                        raise ValueError("row split differs from --split")
                    text, speaker = row[args.text_column], row[args.speaker_column]
                    if not isinstance(text, str) or not text.strip():
                        raise ValueError("text must be a nonempty string")
                    if speaker not in c.speakers:
                        raise ValueError(f"unknown speaker {speaker!r}; expected {c.speakers}")
                    provenance = json_safe({k:row[k] for k in ("text_id", "origin", "source_id", "source_license", "source_url", "teacher_model", "reference_audio") if k in row})
                    audio = row["audio"]
                    if isinstance(audio, dict):
                        audio = io.BytesIO(audio["bytes"]) if audio.get("bytes") is not None else source.parent / audio["path"]
                    else:
                        audio = source.parent / audio
                    name = hashlib.sha256(identifier.encode()).hexdigest()+(".npy" if compact else ".pt")
                    entry = {"record_key":record_key, "id":identifier, "path":f"{args.split}/{name}", "acoustic":c.acoustic_fingerprint,
                             "text_hash":hashlib.sha256(text.strip().encode()).hexdigest(), "text":text,
                             "speaker":speaker, "source_file":str(source), "provenance":provenance}
                    if compact:
                        entry["audio_path"] = str(audio.resolve())
                    json.dumps(entry, ensure_ascii=False, allow_nan=False)  # Validate before expensive DSP.
                    job = (audio, c, c.speakers.index(speaker), feature_dir/name, source.suffix == ".csv", compact, cuda_viterbi)
                except Exception as error:
                    append(rejected_stream, {"record_key":record_key, "id":str(identifier), "source":str(source), "reason":f"{type(error).__name__}: {error}"})
                    rejected_count += 1
                    report_progress()
                    continue
                seen.add(identifier)
                pending.append(((record_key, identifier, source, entry), job))
                if not gpu_decode or len(pending) >= devices * args.decode_batch:
                    dispatch()
        dispatch()
        while in_flight:
            settle(in_flight.popleft())
    if pool:
        pool.shutdown()
    if pitch_devices:
        pitch_devices.close()
    atomic_json(metadata_path, {"identity":identity, "complete":True, "accepted":accepted_count, "rejected":rejected_count})
    print(json.dumps({"accepted":accepted_count, "rejected":rejected_count, "manifest":str(manifest)}))
    if not accepted_count:
        raise SystemExit("no usable records; inspect rejected.jsonl")


if __name__ == "__main__":
    main()
