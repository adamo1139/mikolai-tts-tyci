import unittest

import torch

from tiny_voca import fft_blocks
from tiny_voca.model import cepstrum_response, filtered


class BlockTransformTests(unittest.TestCase):
    def compare_paths(self, compute, *inputs):
        def evaluate(rows, gradient=None):
            token = fft_blocks.block_rows.set(rows)
            try:
                args = [x.detach().requires_grad_() for x in inputs]
                output = compute(*args)
                if gradient is None:
                    gradient = torch.randn_like(output)
                grads = torch.autograd.grad(output, args, gradient)
                return (output, *grads), gradient
            finally:
                fft_blocks.block_rows.reset(token)

        reference, gradient = evaluate(0)
        actual, _ = evaluate(8, gradient)
        for before, after in zip(reference, actual):
            torch.testing.assert_close(after, before, atol=1e-8, rtol=1e-8)

    def test_centered_analysis_and_mel_tail(self):
        for size in (3, 32, 63, 97):
            wave = torch.randn(2, size, dtype=torch.float64)
            window = torch.hann_window(16, dtype=wave.dtype)
            for trim in (False, True):
                self.compare_paths(lambda x: fft_blocks.centered_stft(x, 16, 4, window, "test", drop_last=trim), wave)

    def test_filter_reconstruction_including_boundaries(self):
        for size in (4, 28, 33):
            wave = torch.randn(2, size, dtype=torch.float64)
            response = torch.randn(2, size // 4 + 1, 9, dtype=torch.complex128)
            window = torch.hann_window(16, dtype=wave.dtype)
            self.compare_paths(lambda x, y: filtered(x, y, 16, 4, window), wave, response)

    def test_causal_and_mixed_cepstrum(self):
        x = torch.randn(3, 7, 4, dtype=torch.float64) * 0.1
        self.compare_paths(lambda a: cepstrum_response(a, None, 32), x)
        self.compare_paths(lambda a, b: cepstrum_response(a, b, 32), x, x)
