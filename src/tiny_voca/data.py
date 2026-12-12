"""Training data: acoustic feature files joined with the annotation layer.

Tokens, stress and durations come ONLY from an annotation manifest written by
``tiny_voca.annotate``. The ``tokens`` tensor inside a feature file is a stale
byte encoding from the old front end and is never read here.
"""

from array import array
from collections import OrderedDict
from threading import Lock
from itertools import accumulate
import hashlib
import mmap
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from .audio import convert_wave
from .resident_opus import PCMView
from .compact import load_features, batch_mel
from .text import PHONE_IDS, SYMBOL_TO_ID, VOWELS, frontend_fingerprint

VOWEL_IDS = frozenset(SYMBOL_TO_ID[v] for v in VOWELS)


def continuous_pitch(pitch, voiced, default=0.0, window=5, tolerance=0.45):
    """Clean a pitch track and make it continuous.

    ``pitch`` is log(F0/reference) on voiced frames. Values further than
    ``tolerance`` (about 0.65 octave) from the local median are tracker errors
    (octave jumps); they stay voiced but their value is not trusted. Untrusted
    and unvoiced frames are filled by linear interpolation so the oscillator and
    the pitch predictor see one smooth curve. Returns ``(curve, trusted)``.
    """
    voiced = voiced > 0.5
    trusted = voiced.clone()
    if int(voiced.sum()) >= 3:
        values = pitch[voiced]
        padded = torch.nn.functional.pad(values[None, None], (window // 2, window // 2), mode="replicate")[0, 0]
        median = padded.unfold(0, window, 1).median(dim=1).values
        trusted[voiced.nonzero().squeeze(1)[(values - median).abs() > tolerance]] = False
    index = trusted.nonzero().squeeze(1)
    if index.numel() == 0:
        return torch.full_like(pitch, default), trusted.float()
    position = torch.arange(pitch.numel())
    right = torch.searchsorted(index, position).clamp(max=index.numel() - 1)
    left = (torch.searchsorted(index, position, right=True) - 1).clamp(min=0)
    a, b = index[left], index[right]
    span = (b - a).clamp(min=1).float()
    weight = ((position - a).float() / span).clamp(0, 1)
    curve = pitch[a] * (1 - weight) + pitch[b] * weight
    return curve, trusted.float()


def compact_targets(raw, row, config, voiced_vowels):
    """Clean the private float32 buffer from load_prosody before padding."""
    array = raw.numpy()
    if not np.isfinite(array).all():
        raise ValueError("non-finite features")
    pitch, voiced, energy = array.T
    trusted = voiced > 0.5
    values = pitch[trusted]
    if values.size >= 3:
        padded = np.pad(values, 2, mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(padded, 5)
        median = np.partition(windows, 2, axis=1)[:, 2]
        trusted[trusted] = np.abs(values - median) <= np.float32(0.45)

    # Prefix/suffix scans give the nearest trusted frame on each side.
    index = np.flatnonzero(trusted)
    if index.size:
        pos = np.arange(len(pitch))
        left = np.maximum.accumulate(np.where(trusted, pos, index[0]))
        right = np.minimum.accumulate(np.where(trusted, pos, index[-1])[::-1])[::-1]
        span = np.maximum(1, right - left).astype(np.float32)
        weight = np.clip((pos - left).astype(np.float32) / span, 0, 1)
        pitch[:] = pitch[left] * (1 - weight) + pitch[right] * weight
    else:
        pitch.fill(0)
    # Force vowel voicing only after recording the pitch tracker's trust mask.
    if voiced_vowels:
        vowel = np.repeat([token in VOWEL_IDS for token in row["tokens"]], row["durations"])
        np.maximum(voiced, vowel, out=voiced)
    energy -= config.energy_mean
    energy /= config.energy_scale
    return raw, torch.from_numpy(trusted.astype(np.float32))


class PreparedClipCache:
    """Bound retained CPU tensor storage per rank; concurrent misses may decode in parallel."""
    def __init__(self, dataset, budget, *, targets_only=False):
        self.targets_only = targets_only
        self.dataset = dataset
        self.budget = budget
        self.entries = OrderedDict()
        self.lock = Lock()
        self.used = self.hits = self.target_hits = self.requests = 0

    def __getitem__(self, index):
        item = self.lookup(index)
        if item is None or ("wave" not in item and "pcm48" not in item):
            return self.store(index, self.dataset[index])
        return item

    def lookup(self, index):
        with self.lock:
            self.requests += 1
            if index in self.entries:
                item = self.entries[index][0]
                self.target_hits += 1
                if "wave" in item or "pcm48" in item:
                    self.hits += 1
                self.entries.move_to_end(index)
                return item

    def store(self, index, item):
        # Resident and spilled clips share a single host budget for targets.
        # Always attach the new decoder result, never retain a device view.
        if self.targets_only and "pcm48" in item:
            self._insert(index, {k: v for k, v in item.items() if k != "pcm48"})
            return item
        if isinstance(item.get("pcm48"), PCMView):
            return item  # the host LRU must never pin an entire decoder group
        self._insert(index, item)
        return item

    def _insert(self, index, item):
        size = sum(t.untyped_storage().nbytes() for t in item.values() if torch.is_tensor(t))
        with self.lock:
            if size <= self.budget and index not in self.entries:
                while self.used + size > self.budget:
                    _, (_, removed) = self.entries.popitem(last=False)
                    self.used -= removed
                self.entries[index] = item, size
                self.used += size

    def stats(self):
        with self.lock:
            requests = max(1, self.requests)
            metrics = {"clip_cache_hit_fraction": self.hits / requests, "clip_cache_gib": self.used / 2**30}
            if self.targets_only:
                metrics["target_cache_hit_fraction"] = self.target_hits / requests
            return metrics


class IndexedManifest:
    """Read immutable JSONL records on demand; share file pages across GPU ranks."""
    def __init__(self, path):
        self.offsets = array("Q")
        with path.open("rb") as stream:
            self.data = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) if path.stat().st_size else None
            offset = 0
            for line in stream:
                if line.strip():
                    self.offsets.append(offset)
                offset += len(line)

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, index):
        start = self.offsets[index]
        end = self.data.find(b"\n", start)
        return json.loads(self.data[start:end if end >= 0 else len(self.data)])


class AnnotatedDataset:
    def __init__(self, manifest, config, acoustic_root=None, cache=True, voiced_vowels=False, fused_opus_resample=False,
                 cuda_prosody=False):
        self.manifest = Path(manifest)
        metadata_path = self.manifest.parent / "annotations.json"
        if not metadata_path.exists():
            raise ValueError("not an annotation manifest (legacy byte-token manifests are stale): run tiny_voca.annotate")
        metadata = json.loads(metadata_path.read_text())
        if not metadata.get("complete"):
            raise ValueError("annotation run is incomplete; finish it with --resume before training")
        self.annotation = metadata["fingerprint"]
        self.root = Path(acoustic_root or metadata["acoustic_root"]).resolve()
        from .journal import file_hash
        self.fingerprint = file_hash(self.manifest)
        # Physical LF-delimited records: Unicode separators inside text are data.
        if cache:
            with self.manifest.open("rb") as stream:
                self.rows = [json.loads(line) for line in stream if line.strip()]
        else:
            self.rows = IndexedManifest(self.manifest)
        self.config = config
        self.cuda_prosody = cuda_prosody
        if not self.rows:
            raise ValueError("empty dataset")
        frontend = frontend_fingerprint()
        ids = set()
        self.lengths = []
        for row in self.rows:
            if cuda_prosody and not row["path"].endswith(".npy"):
                raise ValueError("--cuda-prosody requires compact .npy training features")
            if row["id"] in ids:
                raise ValueError("duplicate IDs in manifest")
            ids.add(row["id"])
            self.lengths.append(row["frames"])
            if "durations" not in row or row.get("frontend") != frontend:
                raise ValueError("tokens were produced by a different front end; re-run annotation")
            if row.get("acoustic") != config.acoustic_fingerprint:
                raise ValueError("acoustic feature settings differ from this configuration")
            if row.get("annotation") != self.annotation:
                raise ValueError("manifest rows come from a different annotation run")
            if len(row["tokens"]) != len(row["durations"]) or len(row["tokens"]) != len(row["stress"]):
                raise ValueError(f"token/duration length mismatch: {row['id']}")
            if sum(row["durations"]) != row["frames"] or min(row["durations"]) < 0:
                raise ValueError(f"durations do not cover the frames exactly: {row['id']}")
            if any(d < 1 for t, d in zip(row["tokens"], row["durations"]) if t in PHONE_IDS):
                raise ValueError(f"phoneme without frames: {row['id']}")
            if not 0 < len(row["tokens"]) <= config.max_tokens or not 0 < row["frames"] <= config.max_frames:
                raise ValueError(f"utterance exceeds model limits: {row['id']}")
            if max(row["tokens"]) >= config.vocab_size or min(row["tokens"]) < 1 or row["speaker"] not in config.speakers:
                raise ValueError(f"invalid token or speaker: {row['id']}")
        self._cache = {} if cache else None
        self.fused_opus_resample = fused_opus_resample
        self.voiced_vowels = voiced_vowels

    def __len__(self):
        return len(self.rows)

    def preload(self, indices=None, workers=8):
        """Read feature files into memory up front (about 10 ms each otherwise
        lands on the first training steps). Needs ``cache=True``."""
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(self.__getitem__, range(len(self)) if indices is None else indices))

    def __getitem__(self, index):
        if self._cache is not None and index in self._cache:
            return self._cache[index]
        return self.prepare_item(index)

    def prepare_item(self, index, pcm=None, *, row=None):
        if row is None:
            row = self.rows[index]
        c = self.config
        path = (self.root / row["path"]).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("feature file escapes the acoustic root")
        stored = load_features(path, row, c, pcm, defer_resample=self.fused_opus_resample,
                               defer_targets=self.cuda_prosody)
        t = row["frames"]
        if (("mel" in stored and stored["mel"].shape != (t, c.n_mels)) or stored["prosody"].shape != (t, 3)
                or ("wave" in stored and stored["wave"].shape != (t * c.hop,))):
            raise ValueError(f"feature dimensions differ from the manifest: {path.name}")
        raw = stored["prosody"]
        if self.cuda_prosody:
            if not np.isfinite(raw.numpy()).all():
                raise ValueError("non-finite features")
            prosody = raw
        elif path.suffix == ".npy":
            prosody, trusted = compact_targets(raw, row, c, self.voiced_vowels)
        else:
            if not torch.isfinite(raw).all():
                raise ValueError("non-finite features")
            pitch, trusted = continuous_pitch(raw[:, 0], raw[:, 1])
            voiced = raw[:, 1]
            if self.voiced_vowels:
                vowel = torch.repeat_interleave(torch.tensor([t in VOWEL_IDS for t in row["tokens"]]), torch.tensor(row["durations"]))
                voiced = torch.maximum(voiced, vowel.to(voiced.dtype))
            prosody = torch.stack((pitch, voiced, (raw[:, 2] - c.energy_mean) / c.energy_scale), dim=-1)
        if any(not torch.isfinite(stored[k]).all() for k in ("wave", "mel") if k in stored):
            raise ValueError("non-finite features")
        wave_key = "pcm48" if "pcm48" in stored else "wave"
        item = {
            "tokens": torch.tensor(row["tokens"], dtype=torch.long), "stress": torch.tensor(row["stress"], dtype=torch.long),
            "durations": torch.tensor(row["durations"], dtype=torch.long), "speaker": c.speakers.index(row["speaker"]),
            wave_key: stored[wave_key], **({"mel": stored["mel"]} if "mel" in stored else {"mel_config": c}),
            "prosody": prosody,
        }
        if self.cuda_prosody:
            item["cuda_prosody"] = self.voiced_vowels
        else:
            item["pitch_trusted"] = trusted
        if self._cache is not None:
            self._cache[index] = item
        return item


def pad_batch(items):
    batch = {key: pad_sequence([x[key] for x in items], batch_first=True)
             for key in ("tokens", "stress", "durations")}
    tracks = [x["prosody"] for x in items]
    if "cuda_prosody" in items[0]:
        batch["cuda_prosody"] = items[0]["cuda_prosody"]
        # pad_sequence uses the first dtype. Never downcast a mixed batch.
        if tracks[0].dtype == torch.float16 and any(x.dtype != torch.float16 for x in tracks):
            tracks[0] = tracks[0].float()
    else:
        batch["pitch_trusted"] = pad_sequence([x["pitch_trusted"] for x in items], batch_first=True)
    batch["prosody"] = pad_sequence(tracks, batch_first=True)
    batch["token_lengths"] = torch.tensor([x["tokens"].numel() for x in items])
    batch["frame_lengths"] = torch.tensor([x["prosody"].shape[0] for x in items])
    if any(x["durations"].shape != x["tokens"].shape or x["tokens"].numel() == 0 for x in items):
        raise ValueError("invalid token or duration length")
    if (batch["durations"] < 0).any() or (batch["frame_lengths"] < 1).any():
        raise ValueError("invalid durations or empty utterance")
    if not torch.equal(batch["durations"].sum(1), batch["frame_lengths"]):
        raise ValueError("durations do not sum to the acoustic frame count")
    batch["speakers"] = torch.tensor([x["speaker"] for x in items])
    config = None
    if all("mel" in x for x in items):
        batch["mel"] = pad_sequence([x["mel"] for x in items], batch_first=True)
    else:
        config = next(x["mel_config"] for x in items if "mel_config" in x)
    if any(isinstance(item.get("pcm48"), PCMView) for item in items):
        groups = {}
        host_pcm, host_rows, host_waves, wave_rows = [], [], [], []
        offset = 0
        for row, item in enumerate(items):
            clip = item.get("pcm48")
            if isinstance(clip, PCMView):
                groups.setdefault(clip.group, []).append((row, clip.start, clip.length))
            elif clip is not None:
                host_pcm.append(clip)
                host_rows.append((row, offset, clip.numel()))
                offset += clip.numel()
            else:
                host_waves.append(item["wave"])
                wave_rows.append(row)
        sources = [(group, torch.tensor(rows)) for group, rows in groups.items()]
        if host_rows:
            sources.append((torch.cat(host_pcm), torch.tensor(host_rows)))
        batch["pcm_sources"] = sources
        if wave_rows:
            batch["wave_rows"] = torch.tensor(wave_rows)
            batch["host_waves"] = pad_sequence(host_waves, batch_first=True)
    elif all("pcm48" in item for item in items):
        clips = [item["pcm48"] for item in items]
        batch["pcm48"] = torch.cat(clips)
        batch["pcm_offsets"] = torch.tensor(list(accumulate((clip.numel() for clip in clips), initial=0)))
    else:
        waves = []
        for item in items:
            if "wave" in item:
                waves.append(item["wave"])
            else:
                # A mixed batch can contain a recovered soundfile waveform or legacy features.
                pcm = item["pcm48"].numpy().astype("float32") / 32768
                wave = torch.from_numpy(convert_wave(pcm, 48000, config))
                width = item["prosody"].shape[0] * config.hop
                waves.append(torch.nn.functional.pad(wave, (0, width - wave.numel())))
        batch["wave"] = pad_sequence(waves, batch_first=True)
    return batch, config


def finish_batch(padded, device):
    tensors, config = padded
    batch = {key: value.to(device, non_blocking=True) for key, value in tensors.items()
             if key not in ("pcm_sources", "cuda_prosody")}
    if "cuda_prosody" in tensors:
        from .prosody_cuda import cuda_targets
        batch["prosody"], batch["pitch_trusted"] = cuda_targets(batch, config, tensors["cuda_prosody"])
    if "pcm_sources" in tensors:
        from .opus_resample import resample_groups
        width = batch["prosody"].shape[1] * config.hop
        batch["wave"] = resample_groups(tensors["pcm_sources"], len(batch["frame_lengths"]), width, device)
        if "wave_rows" in batch:
            waves = batch.pop("host_waves")
            batch["wave"].index_copy_(0, batch.pop("wave_rows"), torch.nn.functional.pad(waves, (0, width - waves.shape[1])))
    elif "pcm48" in batch:
        from .opus_resample import resample
        width = batch["prosody"].shape[1] * config.hop
        batch["wave"] = resample(batch.pop("pcm48"), batch.pop("pcm_offsets"), width)
    if config is not None:
        mel = batch_mel(batch["wave"], config)
        valid = torch.arange(mel.shape[1], device=device) < batch["frame_lengths"][:, None]
        batch["mel"] = mel.masked_fill(~valid[:, :, None], 0)
    return batch


def collate(items, device="cpu"):
    return finish_batch(pad_batch(items), device)


class BucketSampler:
    """Random batches of similar length under a padded-frame budget.

    Sampling is with replacement from pools; the generator state and the
    not-yet-used batches are checkpointed, so a resumed run sees the same data.
    """

    def __init__(self, lengths, frame_budget, max_batch, seed, pool=256):
        self.lengths, self.frame_budget, self.max_batch, self.pool = lengths, frame_budget, max_batch, pool
        self.generator = torch.Generator().manual_seed(seed)
        self.pending = []

    def next(self):
        if not self.pending:
            indices = sorted(torch.randint(len(self.lengths), (self.pool,), generator=self.generator).tolist(), key=lambda i: self.lengths[i])
            batches, current = [], []
            for index in indices:
                if current and (len(current) == self.max_batch or (len(current) + 1) * self.lengths[index] > self.frame_budget):
                    batches.append(current)
                    current = []
                current.append(index)
            batches.append(current)
            self.pending = [batches[i] for i in torch.randperm(len(batches), generator=self.generator).tolist()]
        return self.pending.pop()

    def state(self):
        return {"generator": self.generator.get_state(), "pending": [list(b) for b in self.pending]}

    def load_state(self, state):
        self.generator.set_state(state["generator"].cpu())
        self.pending = [list(b) for b in state["pending"]]
