from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf
import torch

from helpers import small_config, write_annotations
from tiny_voca import pack
from tiny_voca.data import AnnotatedDataset
from tiny_voca.train import prepared_opus_stream

ogg = pytest.importorskip("opus_gpu._ogg")


def dataset_at(root):
    c = small_config()
    def edit(row):
        path = root / "features" / row["path"]
        i = int(row["id"][-1])
        raw = torch.load(path, weights_only=True)["prosody"].numpy()
        np.save(path.with_suffix(".npy"), raw.astype(np.float32 if i == 1 else np.float16))
        row["path"] = str(Path(row["path"]).with_suffix(".npy"))
        audio = path.with_suffix(".ogg")
        sf.write(audio, np.sin(np.arange(row["frames"]*c.hop*2-10)*.02) * .2, 48000,
                 format="WAV" if i == 2 else "OGG", subtype="PCM_16" if i == 2 else "OPUS")
        row["audio_path"] = str(audio)
    manifest = write_annotations(root, c, "train", count=5, edit=edit)
    return AnnotatedDataset(manifest, c, cache=False, cuda_prosody=True, fused_opus_resample=True)


def test_resume_and_parity(tmp_path, monkeypatch):
    dataset = dataset_at(tmp_path)
    output = tmp_path / "pack"
    original = pack.encode
    monkeypatch.setattr(pack, "INTERVAL", 2)
    def interrupted(ds, i):
        if i == 3:
            raise OSError("interrupted")
        return original(ds, i)
    with patch.object(pack, "encode", interrupted), pytest.raises(OSError):
        pack.build(dataset, output)
    with pytest.raises(ValueError, match="incomplete"):
        pack.PackedInputs(output, dataset)
    pack.build(dataset, output, resume=True)
    pack.build(dataset, output, resume=True)
    packed = pack.PackedInputs(output, dataset)
    for i, row in enumerate(dataset.rows):
        pcm = None
        if packed.is_opus(i):
            stream = packed._record(i)
            ref = ogg.read_stream(row["audio_path"])
            assert stream.data == ref.data
            for field in ("gain", "frames", "skip", "end", "channels"):
                assert getattr(stream, field) == getattr(ref, field)
            np.testing.assert_array_equal(stream.packet_sizes, ref.packet_sizes)
            pcm = np.zeros((stream.end - stream.skip, 1), dtype=np.int16)
        else:
            assert i == 2
        expected = dataset.prepare_item(i, pcm)
        actual = packed.item(i, pcm)
        for k, v in expected.items():
            if torch.is_tensor(v):
                torch.testing.assert_close(v, actual[k], rtol=0, atol=0)
            else:
                assert v == actual[k]
    with patch.object(dataset, "fingerprint", "other"), pytest.raises(ValueError, match="incompatible"):
        pack.PackedInputs(output, dataset)
    with (output / "records.bin").open("r+b") as f:
        f.write(b"broken")
    with pytest.raises(ValueError, match="corrupt"):
        packed._record(0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gpu_decode(tmp_path):
    from opus_gpu import decode_many
    dataset = dataset_at(tmp_path)
    output = tmp_path / "pack"
    pack.build(dataset, output)
    dataset.packed = pack.PackedInputs(output, dataset)
    paths = [Path(row["audio_path"]) for row in dataset.rows]
    ref = dict(decode_many([p for i,p in enumerate(paths) if i != 2], backend="cuda", output="numpy",
                           workers=1, batch_size=2))
    for p in paths:
        p.unlink()
        p.with_suffix(".npy").unlink()
    batches = [[1, 0, 1], [2], [4, 3], [0]]
    source = iter((batch, i) for i, batch in enumerate(batches))
    stream = prepared_opus_stream(dataset, source.__next__, len(batches), None, None, 0, None, 2, 1)
    for n, (indices, (items, step)) in enumerate(zip(batches, stream, strict=True)):
        assert step == n
        for i, item in zip(indices, items, strict=True):
            if i == 2:
                assert "wave" in item
            else:
                np.testing.assert_array_equal(item["pcm48"].numpy(), ref[paths[i]].ravel())


def test_prefetch_across_fallback_and_last_short_group(tmp_path):
    dataset = dataset_at(tmp_path)
    output = tmp_path / "pack"
    pack.build(dataset, output)
    packed = dataset.packed = pack.PackedInputs(output, dataset)
    groups = []

    def decode_group(streams, indices, *, output):
        groups.append(indices)
        for i, stream in zip(indices, streams, strict=True):
            yield np.full((stream.end - stream.skip, 1), i, dtype=np.int16)

    packed.decode = lambda device, requests, size, queue: packed._decode_groups(requests, size, queue, decode_group)
    for row in dataset.rows:
        Path(row["audio_path"]).unlink()
        (dataset.root / row["path"]).unlink()
    batches = [[1, 0, 1], [2], [4, 3], [0]]
    source = iter((batch, i) for i, batch in enumerate(batches))
    stream = prepared_opus_stream(dataset, source.__next__, len(batches), None, None, 0, None, 2, 1)
    for n, (indices, (items, step)) in enumerate(zip(batches, stream, strict=True)):
        assert step == n
        for i, item in zip(indices, items, strict=True):
            if i == 2:
                assert "wave" in item
            else:
                assert (item["pcm48"] == i).all()
    assert groups == [[1, 0], [4, 3], [0]]


def test_reserve_and_decoder_recovery(tmp_path):
    dataset = dataset_at(tmp_path)
    output = tmp_path / "pack"
    with pytest.raises(OSError, match="reserve"):
        pack.build(dataset, output, reserve_bytes=2**60)
    pack.build(dataset, output, resume=True)
    packed = pack.PackedInputs(output, dataset)
    groups = []

    def decode_group(streams, indices, *, output):
        groups.append(indices)
        for i in indices:
            if i == 1:
                raise ValueError("1: libopus error -1")
            yield i

    received = {}
    list(packed._decode_groups(((received, i) for i in (0, 1, 3)), 3, None, decode_group))
    assert groups == [[0, 1, 3], [3]]
    assert received[0] == 0 and received[3] == 3
    assert "wave" in packed.item(1, received[1])
