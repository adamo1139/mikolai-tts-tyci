"""Numerical checks for GAN batching, optimizer restore, and CUDA graph replay."""
import pytest
import torch

from tiny_voca import fft_blocks
from tiny_voca.critic_graphs import CriticGraphs, generator_losses, paired_loss
from tiny_voca.losses import Discriminators, discriminator_loss
from tiny_voca.train import clip_checked, restore_adamw


def test_paired_critics():
    torch.manual_seed(2)
    d = Discriminators(periods=(2, 5), resolutions=((128, 32),))
    real, fake = torch.randn(2, 5, 1024)
    fake.requires_grad_()
    a, b = d.prepare_inputs(real), d.prepare_inputs(fake)
    reference = discriminator_loss(d.evaluate(a), d.evaluate([x.detach() for x in b]))
    reference.backward()
    grads = [p.grad.clone() for p in d.parameters()]
    d.zero_grad(set_to_none=True)
    paired = paired_loss(d, [torch.cat((x, y.detach())) for x, y in zip(a, b)])
    paired.backward()
    torch.testing.assert_close(paired, reference)
    for grad, param in zip(grads, d.parameters()):
        torch.testing.assert_close(param.grad, grad, atol=1e-6, rtol=1e-4)
    assert fake.grad is None


def test_restore_adamw_implementation_and_nonfinite_check():
    layer = torch.nn.Linear(2, 1)
    old = torch.optim.AdamW(layer.parameters(), foreach=True)
    layer(torch.ones(1, 2)).sum().backward()
    old.step()
    new = torch.optim.AdamW(layer.parameters(), fused=True)
    restore_adamw(new, old.state_dict())
    assert new.param_groups[0]["fused"] and new.param_groups[0]["foreach"] is None
    new.step()
    assert new.state[layer.weight]["step"].item() == 2
    layer.weight.grad.fill_(float("nan"))
    with pytest.raises(RuntimeError):
        clip_checked(layer, 10, True)


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_l1(dtype):
    from tiny_voca.feature_matching import feature_l1
    x = torch.randn(4, 17, 137, device="cuda", dtype=dtype, requires_grad=True)
    y = torch.randn_like(x)
    y[:, :, 0] = x.detach()[:, :, 0]
    weights = torch.tensor([.2, .2, .2, 0.], device="cuda")
    expected = ((x.float() - y.float()).abs().mean((1, 2)) * weights).sum()
    actual = feature_l1(x, y, weights)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual * 7., x)[0],
                               torch.autograd.grad(expected * 7., x)[0])


@pytest.mark.parametrize("device,bf16,capture", [
    ("cpu", False, False),
    pytest.param("cuda", False, True, marks=cuda),
    pytest.param("cuda", True, True, marks=cuda),
    pytest.param("cuda", True, False, marks=cuda),
])
def test_critic_graphs(device, bf16, capture):
    torch.manual_seed(11)
    d = Discriminators(periods=(2,), resolutions=((128, 32),), bf16=bf16).to(device)
    graphs = CriticGraphs(d, 3, 1024, 30., fused=device == "cuda", capture=capture)
    params = tuple(d.parameters())
    opt = torch.optim.AdamW(params, fused=device == "cuda", lr=0.001)
    token = fft_blocks.block_rows.set(128)
    tol = dict(atol=1e-5, rtol=1e-3) if not bf16 else dict(atol=0.003, rtol=0.04)
    try:
        # First warm, then capture, then reuse after a short eager update.
        for n, width in [(3, 1024), (5, 1024), (2, 512), (1, 1024), (6, 1024)]:
            real, fake = torch.randn(2, n, width, device=device)
            fake.requires_grad_()
            opt.zero_grad(set_to_none=True)
            expected = discriminator_loss(d(real), d(fake.detach()))
            expected.backward()
            # Release the reference graph's default-stream AccumulateGrad
            # nodes before the separate side stream captures its backward.
            expected = expected.detach()
            if not graphs.accepts(fake):
                assert width == 512
                opt.step()
                continue
            grads = [p.grad.clone() for p in params]
            opt.zero_grad(set_to_none=True)
            actual = graphs.backward_d(real, fake)
            torch.testing.assert_close(actual, expected, **tol)
            # Compare the update vector, as cuDNN can pick a different
            # convolution algorithm when scoring real and fake together.
            ref = torch.nn.utils.parameters_to_vector(grads)
            delta = torch.nn.utils.parameters_to_vector([p.grad for p in params]) - ref
            assert delta.norm() / ref.norm() < (0.015 if bf16 else 0.001)
            clip_checked(d, 10, device == "cuda")
            opt.step()
            d.requires_grad_(False)
            a, m = generator_losses(d, d.prepare_inputs(real), d.prepare_inputs(fake))
            g, = torch.autograd.grad(a + 30. * m, fake)
            ar, mr, gr = graphs.backward_g(real, fake)
            d.requires_grad_(True)
            torch.testing.assert_close(ar, a, **tol)
            torch.testing.assert_close(mr, m, **tol)
            # Changing the convolution batch can flip isolated signs near zero
            # in L1. Compare the entire waveform gradient, including tail rows.
            relative = (gr - g).norm() / g.norm()
            assert relative < (0.03 if bf16 else 0.003)
            assert graphs.replayed == (capture and n != 3)
            if not capture:
                assert graphs.d.graph is graphs.g.graph is None
    finally:
        fft_blocks.block_rows.reset(token)


@cuda
def test_gan_training_step_and_optimizer_restore():
    from helpers import sample, small_config
    from tiny_voca.data import collate
    from tiny_voca.train import TrainingSystem, WEIGHTS, optimize_step

    c = small_config()
    system = TrainingSystem(c, amp_bf16=True).cuda()
    critics = Discriminators(periods=(2,), resolutions=((128, 32),), bf16=True).cuda()
    graphs = CriticGraphs(critics, 3, 1024, 30., fused=True)
    opt = torch.optim.AdamW(system.parameters())
    d_opt = torch.optim.AdamW(critics.parameters())
    recipe = dict(weights=WEIGHTS, learning_rate=0.0006, warmup=1, lr_half_life=0, teacher_hold=0,
                  teacher_ramp=1, teacher_final=0, gan_start=501000, gan_ratio=2, gan_ramp=1,
                  grad_clip=10, crop_samples=1024, crops=2, feature_matching=30., gan_scale_max=2000.)
    batch = collate([sample(c), sample(c, 1)], "cuda")
    for step in range(501000, 501004):
        if step == 501001:
            for module, old in ((system, opt), (critics, d_opt)):
                new = torch.optim.AdamW(module.parameters(), fused=True)
                restore_adamw(new, old.state_dict())
                assert all(s["step"].is_cuda and s["step"].item() == 1 for s in new.state.values())
                if module is system:
                    opt = new
                else:
                    d_opt = new
        fast = step > 501000
        result = optimize_step(system, critics, opt, d_opt, batch, step, recipe, shortest=10000,
                               paired_critics=fast, critic_graphs=graphs if fast else None,
                               fused_matching=fast, async_check=fast)
        assert graphs.replayed == fast
        assert result["gan_ratio"] == 2 and result["gan_scale"] > 0
        assert torch.isfinite(torch.tensor(list(result.values()))).all()
