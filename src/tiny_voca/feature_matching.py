"""Fused FP32 L1 reductions for GAN feature maps with one weight per crop."""
import torch
import triton
import triton.language as tl


@triton.jit
def _l1(x, target, weights, output, upstream, width: tl.constexpr,
        backward: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(1)
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    idx = row * width + col
    a = tl.load(x + idx, col < width, 0.).to(tl.float32)
    b = tl.load(target + idx, col < width, 0.).to(tl.float32)
    weight = tl.load(weights + row)
    if backward:
        sign = tl.where(a > b, 1., tl.where(a < b, -1., 0.))
        tl.store(output + idx, sign * (weight * tl.load(upstream) / width), col < width)
    else:
        partial = tl.sum(tl.abs(a - b), axis=0)
        tl.store(output + row * tl.num_programs(0) + tl.program_id(0), partial * weight)


class _FeatureL1(torch.autograd.Function):
    @staticmethod
    def forward(ctx, fake, real, weights):
        width = fake.numel() // len(fake)
        grid = (triton.cdiv(width, 1024), len(fake))
        parts = fake.new_empty((grid[1], grid[0]), dtype=torch.float32)
        _l1[grid](fake, real, weights, parts, None, width, False, 1024)
        ctx.save_for_backward(fake, real, weights)
        ctx.grid, ctx.width = grid, width
        return parts.sum() / width

    @staticmethod
    def backward(ctx, upstream):
        fake, real, weights = ctx.saved_tensors
        grad = torch.empty_like(fake)
        _l1[ctx.grid](fake, real, weights, grad, upstream, ctx.width, True, 1024)
        return grad, None, None


def feature_l1(fake, real, weights):
    # The critic returns NCHW tensors. Materialize other layouts only if needed.
    return _FeatureL1.apply(fake.contiguous(), real.detach().contiguous(), weights.contiguous())
