"""Reusable cuFFT batch shapes for variable-length training batches."""
from contextvars import ContextVar

import torch
from torch.nn import functional as F

from .fft_trace import fft_range


block_rows = ContextVar("fft_block_rows", default=0)


def transform_blocks(windows, rows, site, hop=None, *, inverse_size=None):
    """Transform contiguous rows independently; only the final launch needs padding."""
    width = windows.shape[-1]
    flat = windows.reshape(-1, width)
    pieces = []
    for block in flat.split(rows):
        count = block.shape[0]
        if count < rows:
            block = F.pad(block, (0, 0, 0, rows - count))
        with fft_range(site, block, inverse_size or width, hop):
            transformed = (torch.fft.irfft(block, n=inverse_size) if inverse_size is not None
                           else torch.fft.rfft(block))
            pieces.append(transformed[:count])
    result = pieces[0] if len(pieces) == 1 else torch.cat(pieces)
    return result.view(*windows.shape[:-1], inverse_size or width // 2 + 1)


def centered_stft(wave, fft, hop, window, site, *, drop_last=False):
    rows = block_rows.get()
    if not rows:
        with fft_range(site, wave, fft, hop):
            result = torch.stft(wave, fft, hop, window=window, center=True,
                                pad_mode="constant", return_complex=True)
        return result[..., :-1] if drop_last else result
    frames = F.pad(wave, (fft // 2, fft // 2)).unfold(-1, fft, hop)
    if drop_last:
        frames = frames[..., :-1, :]
    return transform_blocks(frames * window, rows, site, hop).transpose(-1, -2)


def synthesis_istft(spectrum, fft, hop, window, length):
    rows = block_rows.get()
    if not rows:
        with fft_range("vocoder/istft", spectrum, fft, hop):
            return torch.istft(spectrum, fft, hop, window=window, center=True, length=length)

    frames = transform_blocks(spectrum.transpose(-1, -2).contiguous(), rows, "vocoder/istft", hop,
                              inverse_size=fft)
    count = frames.size(1)
    output_shape = (1, (count - 1) * hop + fft)

    def overlap_add(columns):
        return F.fold(columns, output_shape, (1, fft), stride=(1, hop)).flatten(1)

    signal = overlap_add((frames * window).transpose(1, 2).contiguous())
    envelope = overlap_add(window.square()[None, :, None].expand(1, fft, count))
    # Synthesis uses a Hann window with fourfold overlap; the retained center
    # always has nonzero coverage, including the first and last samples.
    region = slice(fft // 2, fft // 2 + length)
    return signal[:, region] / envelope[:, region]


def warm_plans(device, widths, rows):
    # Construct both the forward plan and RFFT's autograd plan before the
    # decoder gets the GPU. Use no model parameters or random numbers.
    for width in sorted(set(widths)):
        example = torch.zeros(rows, width, device=device, requires_grad=True)
        spectrum = torch.fft.rfft(example)
        torch.autograd.grad(spectrum, example, torch.ones_like(spectrum))
        frequencies = spectrum.detach().requires_grad_()
        reconstructed = torch.fft.irfft(frequencies, n=width)
        torch.autograd.grad(reconstructed, frequencies, torch.ones_like(reconstructed))
    torch.cuda.synchronize(device)
