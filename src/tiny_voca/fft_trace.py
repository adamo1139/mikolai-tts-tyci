"""FFT diagnostics enabled only inside an explicit Nsight capture."""
from contextlib import contextmanager, nullcontext

import torch


active = False


def fft_range(site, tensor, fft, hop=None):
    if not active or not tensor.is_cuda:
        return nullcontext()
    return _capture(site, tensor, fft, hop)


@contextmanager
def _capture(site, tensor, fft, hop):
    cache = torch.backends.cuda.cufft_plan_cache[tensor.device.index]
    before = cache.size
    label = (f"fft/{site} shape={tuple(tensor.shape)} stride={tensor.stride()} "
             f"dtype={tensor.dtype} fft={fft} hop={hop} plans={before}/{cache.max_size}")
    with torch.cuda.nvtx.range(label):
        yield
        after = cache.size
        if after != before:
            torch.cuda.nvtx.mark(f"fft/{site} plans_after={after}")
