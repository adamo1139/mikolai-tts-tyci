"""Fused 48 kHz mono PCM16 -> padded 24 kHz float32 targets for compact training."""
from functools import lru_cache

import torch
import triton
import triton.language as tl


@triton.jit
def _decimate(pcm, offsets, taps, wave, width, BLOCK: tl.constexpr):
    row = tl.program_id(1)
    begin = tl.load(offsets + row)
    length = tl.load(offsets + row + 1) - begin
    sample = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0, tl.float32)
    # Centered 41-tap FIR, zero extension at both ends of each recording.
    for tap in tl.static_range(41):
        src = sample * 2 + tap - 20
        value = tl.load(pcm + begin + src, (src >= 0) & (src < length), other=0)
        acc += value.to(tl.float32) * tl.load(taps + tap)
    result = tl.minimum(1., tl.maximum(-1., acc * (1. / 32768.)))
    tl.store(wave + row * width + sample, tl.where(sample * 2 < length, result, 0.), sample < width)


@lru_cache(maxsize=16)
def _taps(device):
    from scipy.signal import firwin
    # scipy.signal.resample_poly(up=1, down=2), default Kaiser window.
    return torch.tensor(firwin(41, 0.5, window=("kaiser", 5.0)), dtype=torch.float32, device=device)


def resample(pcm, offsets, width):
    batch = offsets.numel() - 1
    wave = torch.empty((batch, width), device=pcm.device, dtype=torch.float32)
    with torch.cuda.device(pcm.device):
        _decimate[(triton.cdiv(width, 256), batch)](pcm, offsets, _taps(pcm.device), wave, width, BLOCK=256, enable_fp_fusion=False)
    return wave
