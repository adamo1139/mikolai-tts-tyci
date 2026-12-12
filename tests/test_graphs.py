from unittest.mock import patch

import pytest
import torch

from helpers import sample, small_config
from tiny_voca import fft_blocks
from tiny_voca.data import collate
from tiny_voca.graphs import TrainingGraphs, parse_buckets, select_bucket, stage
from tiny_voca.train import TrainingSystem, WEIGHTS, optimize_step


def test_bucket_selection():
    c = small_config()
    shapes = parse_buckets("3x70x18,2x60x12", c, 4)
    assert select_bucket(shapes, collate([sample(c)] * 2)) == (2, 60, 12)
    assert select_bucket(shapes, collate([sample(c)])) is None
    assert select_bucket([(2, 50, 12)], collate([sample(c)] * 2)) is None
    for invalid in ("2x60", "4x600x60", "2x60x-1", "5x90x13", "1x1xz"):
        with pytest.raises(ValueError):
            parse_buckets(invalid, c, 4)


def test_padding_masks_loss_metrics_and_gradients():
    c = small_config()
    model = TrainingSystem(c).eval()
    inputs = collate([sample(c), sample(c, 1)])
    storage = {}
    stage(collate([sample(c)] * 3), (3, 60, 16), c.hop, storage)
    stage(inputs, (3, 60, 16), c.hop, storage)
    with patch("torch.randn", torch.zeros):
        loss, terms, _ = model.objective(inputs, 0, random_phase=False, validated=True)
        loss.backward()
        grads = [p.grad.clone() for p in model.parameters()]
        model.zero_grad(set_to_none=True)
        other, padded, _ = model.objective(storage, 0, random_phase=False, validated=True, padded_rows=True)
        other.backward()
    for k in terms:
        torch.testing.assert_close(padded[k], terms[k], atol=2e-5, rtol=2e-5, msg=k)
    for grad, param in zip(grads, model.parameters()):
        torch.testing.assert_close(param.grad, grad, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_graph_replay():
    c = small_config()
    model = TrainingSystem(c, amp_bf16=torch.cuda.is_bf16_supported()).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    recipe = dict(weights=WEIGHTS, learning_rate=1e-4, warmup=1, lr_half_life=0, teacher_hold=0,
                  teacher_ramp=1, teacher_final=0, gan_start=None, grad_clip=10)
    graphs = TrainingGraphs("2x60x16", c, 2)
    token = fft_blocks.block_rows.set(64)
    try:
        for i, size in enumerate((2, 2, 1, 2, 2)):
            batch = collate([sample(c, i % 2)] * size, "cuda")
            window = {}
            recipe["teacher_final"] = float(i == 3)
            before = model.mel_head.weight.detach().clone()
            host = optimize_step(model, None, optimizer, None, batch, i+1, recipe, metric_window=window, graphs=graphs)
            assert graphs.replayed == (i in (1, 3, 4))
            assert host["utterances"] == size
            assert not torch.equal(before, model.mel_head.weight)
            keys, values = next(iter(window.items()))
            assert torch.isfinite(values).all()
            assert values[keys.index("teacher_fraction")].item() == float(i == 3)
            assert values[keys.index("frames")].item() == batch["frame_lengths"].sum().item()
    finally:
        fft_blocks.block_rows.reset(token)


def test_recommendation_leaves_sampler_alone():
    from types import SimpleNamespace
    from tiny_voca.data import BucketSampler
    from tiny_voca.graphs import recommend_bucket

    sampler = BucketSampler([56] * 16, 224, 4, 887, pool=16)
    sampler.next()
    state = sampler.state()
    packed = SimpleNamespace(token_count=lambda i: 12)
    spec, fraction = recommend_bucket(sampler, packed, list(range(16)), small_config(), samples=16)
    assert (spec, fraction) == ("4x56x16", 1.0)
    assert state["pending"] == sampler.pending
    assert torch.equal(state["generator"], sampler.generator.get_state())
