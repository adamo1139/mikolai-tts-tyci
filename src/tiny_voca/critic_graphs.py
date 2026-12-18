"""Fixed-size GAN crop chunks with optional CUDA graph replay."""
import torch
from torch import nn

from . import fft_blocks
from .losses import discriminator_loss, generator_gan_loss


def paired_loss(critics, inputs, weights=None):
    """The critics have no batch statistics. Score real rows followed by fake rows."""
    real, fake = [], []
    for score, _ in critics.evaluate(inputs):
        r, f = score.chunk(2)
        real.append((r, ()))
        fake.append((f, ()))
    return discriminator_loss(real, fake, weights)


def generator_losses(critics, real_inputs, fake_inputs, weights=None, *, fused=False):
    with nn.utils.parametrize.cached():
        with torch.no_grad():
            real_features = critics.evaluate(real_inputs, features_only=True)
        return generator_gan_loss(real_features, critics.evaluate(fake_inputs), weights, fused=fused)


class _Phase:
    """Warm on one actual chunk, then capture and replay with fixed addresses."""

    def __init__(self, stream, evaluate):
        self.stream, self.evaluate = stream, evaluate
        self.graph = None
        self.warm = False

    def _fixed_shape(self):
        # Shape is already fixed. Padding each critic FFT to the much larger
        # generator block size wastes memory and repeats on every replay.
        token = fft_blocks.block_rows.set(0)
        try:
            return self.evaluate()
        finally:
            fft_blocks.block_rows.reset(token)

    def run(self):
        if self.stream is None:
            return self._fixed_shape()
        if self.graph is None:
            current = torch.cuda.current_stream()
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream):
                if not self.warm:
                    self.outputs = self._fixed_shape()
                    self.warm = True
                    current.wait_stream(self.stream)
                    return self.outputs
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=self.stream, capture_error_mode="thread_local"):
                    self.outputs = self._fixed_shape()
            current.wait_stream(self.stream)
        self.graph.replay()
        return self.outputs


class CriticGraphs:
    """Two bounded graphs. The D optimizer update stays between the two phases.

    Only waveform crops cross the graph boundary. Each phase computes its own
    spectral inputs, avoiding any saved activation shared across replays.
    """

    def __init__(self, critics, rows, width, matching, *, fused=False, capture=True):
        self.critics = critics
        self.matching = matching
        self.fused = fused
        device = next(critics.parameters()).device
        self.audio = torch.empty(2 * rows, width, device=device)
        self.weights = torch.empty(rows, device=device)
        # Keep independent storage for the optimizer's gradients. Captured
        # foreach kernels add into these same buffers for every chunk.
        self.params = tuple(critics.parameters())
        self.grads = tuple(torch.empty_like(p) for p in self.params)
        # Eager execution preserves staging, tail masks, FFT shapes and the
        # optimizer boundary, without creating a capture stream or graph.
        stream = torch.cuda.Stream(device=device) if capture else None
        self.d = _Phase(stream, self._discriminator)
        self.g = _Phase(stream, self._generator)
        self.replayed = False

    def accepts(self, wave):
        self.replayed = False
        return wave.shape[1] == self.audio.shape[1] and wave.dtype == self.audio.dtype

    @torch.no_grad()
    def _stage(self, real, fake, start):
        rows = len(self.weights)
        n = min(len(real) - start, rows)
        if n < rows:
            self.audio.zero_()
        self.audio[:n].copy_(real[start:start+n])
        self.audio[rows:rows+n].copy_(fake[start:start+n])
        # Every reduction uses the full batch denominator, even on the tail.
        self.weights[:n].fill_(1 / len(real))
        self.weights[n:].zero_()
        return n

    def _discriminator(self):
        with nn.utils.parametrize.cached():
            loss = paired_loss(self.critics, self.critics.prepare_inputs(self.audio), self.weights)
        # Explicit accumulation into persistent buffers also handles chunks
        # after the first replay within the same optimizer step.
        partials = torch.autograd.grad(loss, self.params)
        torch._foreach_add_(self.grads, partials)
        return loss.detach()

    def _generator(self):
        real, fake = self.audio.chunk(2)
        fake = fake.detach().requires_grad_(True)
        adv, fm = generator_losses(self.critics, self.critics.prepare_inputs(real),
                                   self.critics.prepare_inputs(fake), self.weights, fused=self.fused)
        grad, = torch.autograd.grad(adv + self.matching * fm, fake)
        return adv.detach(), fm.detach(), grad

    def backward_d(self, real, fake):
        for p, grad in zip(self.params, self.grads):
            p.grad = grad
        torch._foreach_zero_(self.grads)
        total = real.new_zeros(())
        for start in range(0, len(real), len(self.weights)):
            self._stage(real, fake, start)
            total.add_(self.d.run())
        return total

    def backward_g(self, real, fake):
        adv, fm, grad = fake.new_zeros(()), fake.new_zeros(()), torch.empty_like(fake)
        for start in range(0, len(fake), len(self.weights)):
            n = self._stage(real, fake, start)
            a, m, g = self.g.run()
            adv.add_(a)
            fm.add_(m)
            grad[start:start+n].copy_(g[:n])
        self.replayed = self.g.graph is not None
        return adv, fm, grad
