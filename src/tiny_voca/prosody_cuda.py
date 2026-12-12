"""Batched training targets from compact pYIN features, one row per utterance."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack_voiced(raw, packed, width, BLOCK: tl.constexpr):
    # pad_sequence fills the tail with zeros, so padded frames are unvoiced.
    row = tl.program_id(0) * width
    t = tl.arange(0, BLOCK)
    voiced = tl.load(raw + 3 * (row + t) + 1, t < width, 0.) > 0.5
    index = tl.cumsum(voiced.to(tl.int32), 0) - 1
    pitch = tl.load(raw + 3 * (row + t), t < width, 0.)
    tl.store(packed + row + index, pitch, voiced)


@triton.jit
def _max(a, b):
    return tl.maximum(a, b)


@triton.jit
def _min(a, b):
    return tl.minimum(a, b)


@triton.jit
def _targets(raw, packed, lengths, tokens, ends, out, mask, width, n_tokens,
             mean, scale, VOWELS: tl.constexpr, BLOCK: tl.constexpr, SEARCH: tl.constexpr):
    i = tl.program_id(0)
    row = i * width
    t = tl.arange(0, BLOCK)
    valid = t < tl.load(lengths + i)
    pitch = tl.load(raw + 3 * (row + t), valid, 0.)
    voice = tl.load(raw + 3 * (row + t) + 1, valid, 0.)
    energy = tl.load(raw + 3 * (row + t) + 2, valid, 0.)
    voiced = voice > 0.5

    # Median of the five nearest voiced observations, replicating edges.
    # After discarding the two outer extrema the median is the center
    # pitch clamped between the two remaining observations.
    k = tl.cumsum(voiced.to(tl.int32), 0) - 1
    last = tl.sum(voiced.to(tl.int32), 0) - 1
    p = packed + row
    a = tl.load(p + tl.maximum(k - 2, 0), voiced, 0.)
    b = tl.load(p + tl.maximum(k - 1, 0), voiced, 0.)
    d = tl.load(p + tl.minimum(k + 1, last), voiced, 0.)
    e = tl.load(p + tl.minimum(k + 2, last), voiced, 0.)
    x = tl.maximum(tl.minimum(a, b), tl.minimum(d, e))
    y = tl.minimum(tl.maximum(a, b), tl.maximum(d, e))
    median = tl.maximum(tl.minimum(x, y), tl.minimum(pitch, tl.maximum(x, y)))
    trusted = voiced & ((last < 2) | (tl.abs(pitch - median) <= 0.45))

    # Interpolate between trusted observations, extending the endpoints.
    prev = tl.associative_scan(tl.where(trusted, t, -1), 0, _max)
    nxt = tl.associative_scan(tl.where(trusted, t, BLOCK), 0, _min, reverse=True)
    left = tl.where(prev < 0, nxt, prev)
    right = tl.where(nxt == BLOCK, prev, nxt)
    has_pitch = valid & (left < BLOCK)
    lo = tl.load(raw + 3 * (row + left), has_pitch, 0.)
    hi = tl.load(raw + 3 * (row + right), has_pitch, 0.)
    weight = tl.div_rn((t - left).to(tl.float32), tl.maximum(right - left, 1).to(tl.float32))
    weight = tl.maximum(0., tl.minimum(1., weight))
    curve = lo * (1. - weight) + hi * weight

    if VOWELS:
        # First token ending strictly after this frame (skip zero durations).
        low = tl.full((BLOCK,), 0, tl.int32)
        high = tl.full((BLOCK,), n_tokens, tl.int32)
        for _ in tl.static_range(SEARCH):
            mid = (low + high) // 2
            end = tl.load(ends + i * n_tokens + mid, valid & (low < high), 0)
            low = tl.where((low < high) & (end <= t), mid + 1, low)
            high = tl.where(end > t, mid, high)
        token = tl.load(tokens + i * n_tokens + low, valid & (low < n_tokens), 0)
        vowel = ((VOWELS >> token) & 1).to(tl.float32)
        voice = tl.maximum(voice, vowel)

    offset = out + 3 * (row + t)
    tl.store(offset, tl.where(valid, curve, 0.), t < width)
    tl.store(offset + 1, tl.where(valid, voice, 0.), t < width)
    tl.store(offset + 2, tl.where(valid, tl.div_rn(energy - mean, scale), 0.), t < width)
    tl.store(mask + row + t, trusted.to(tl.float32), t < width)


def cuda_targets(batch, config, voiced_vowels):
    from .data import VOWEL_IDS
    raw = batch["prosody"].float()
    rows, width, _ = raw.shape
    tokens = batch["tokens"]
    n_tokens = tokens.shape[1]
    block = triton.next_power_of_2(width)
    warps = 8 if block >= 2048 else 4
    with torch.cuda.device(raw.device):
        packed = raw.new_empty((rows, width))
        result = torch.empty_like(raw)
        trusted = torch.empty_like(packed)
        ends = batch["durations"].cumsum(1) if voiced_vowels else None
        vowels = sum(1 << v for v in VOWEL_IDS) if voiced_vowels else 0
        _pack_voiced[(rows,)](raw, packed, width, block, num_warps=warps)
        _targets[(rows,)](raw, packed, batch["frame_lengths"], tokens, ends, result, trusted,
                          width, n_tokens, float(config.energy_mean), float(config.energy_scale),
                          vowels, block, config.max_tokens.bit_length(), num_warps=warps, enable_fp_fusion=False)
    return result, trusted
