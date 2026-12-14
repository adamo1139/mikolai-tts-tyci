import copy
import json
import sys

import pytest
import torch

from helpers import sample, small_config, write_annotations
from test_model import RECIPE
from tiny_voca import train


pytestmark = pytest.mark.skipif(not hasattr(torch.nn.utils, "clip_grads_with_norm_"),
                                reason="separate norm and clipping helpers unavailable")


def test_guard_matches_strict_clipping_and_preserves_strict_default():
    module = torch.nn.Linear(2, 1)
    control = copy.deepcopy(module)
    for model in (module, control):
        model(torch.tensor([[12., 24.]])).sum().backward()
    expected = train.clip_checked(control, 1., False)
    actual = train.clip_checked(module, 1., False, skip_nonfinite=True,
                                loss=torch.tensor(1.), stage="generator", step=0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for p, q in zip(module.parameters(), control.parameters()):
        torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
    module.weight.grad.fill_(float("inf"))
    with pytest.raises(RuntimeError, match="non-finite"):
        train.clip_checked(module, 1., False)


@pytest.mark.parametrize("loss, gradient", [(float("nan"), 1.), (1., 1e30)])
def test_nonfinite_loss_or_norm_overflow_with_finite_gradients(loss, gradient, capsys):
    module = torch.nn.Linear(2, 1)
    module.weight.grad = torch.full_like(module.weight, gradient)
    assert train.clip_checked(module, 1., False, skip_nonfinite=True,
                              loss=torch.tensor(loss), stage="generator", step=0) is None
    assert module.weight.grad is None
    assert json.loads(capsys.readouterr().err)["bad_grad_count"] == 0


@pytest.mark.parametrize("stage", ["generator", "discriminator"])
def test_local_skip_keeps_adam_state_and_reduction_schema(stage, monkeypatch, capsys):
    torch.manual_seed(12)
    monkeypatch.setenv("RANK", "6")
    config = small_config()
    system = train.TrainingSystem(config)
    critics = train.Discriminators(periods=(2,), resolutions=((256, 64),))
    opt = torch.optim.AdamW(system.parameters())
    d_opt = torch.optim.AdamW(critics.parameters())
    batch = train.collate([sample(config)])

    def update(step, window):
        return train.optimize_step(system, critics, opt, d_opt, batch, step, RECIPE,
                                   metric_window=window, paired_critics=True, skip_nonfinite=True)

    good, skipped = {}, {}
    assert update(1, good)["skipped_nonfinite"] == 0
    target, optimizer = (system, opt) if stage == "generator" else (critics, d_opt)
    before = copy.deepcopy(optimizer.state_dict())
    weights = copy.deepcopy(system.state_dict())
    name, param = next(target.named_parameters())
    with param.register_hook(lambda grad: torch.full_like(grad, float("nan"))):
        assert update(2, skipped)["skipped_nonfinite"] == 1
    log = json.loads(capsys.readouterr().err)
    assert (log["stage"], log["step"], log["rank"]) == (stage, 3, 6)
    assert name in log["bad_grad_names"]
    assert skipped.keys() == good.keys()
    keys, values = next(iter(skipped.items()))
    assert values[keys.index("frames")] > 0
    assert torch.count_nonzero(values) == 1
    torch.testing.assert_close(system.state_dict(), weights, rtol=0, atol=0)
    torch.testing.assert_close(optimizer.state_dict()["state"], before["state"], rtol=0, atol=0)
    assert all(p.grad is None for p in target.parameters())
    assert next(iter(d_opt.state.values()))["step"] == (2 if stage == "generator" else 1)
    assert update(3, skipped)["skipped_nonfinite"] == 0
    assert torch.isfinite(values).all()


def test_resume_and_repeated_failures_preserve_checkpoint(tmp_path, monkeypatch):
    c = small_config()
    out = tmp_path / "out"
    config = tmp_path / "config.json"
    config.write_text(json.dumps(c.to_dict()))
    argv = ["train", "--train", str(write_annotations(tmp_path, c, "train")),
            "--validation", str(write_annotations(tmp_path, c, "validation")),
            "--config", str(config), "--output", str(out), "--no-gan", "--device", "cpu",
            "--max-batch", "2", "--batch-frames", "200", "--log-every", "2"]
    monkeypatch.setattr(sys, "argv", argv + ["--steps", "1"])
    train.main()
    checkpoint = out / "last.pt"
    original = checkpoint.read_bytes()
    ctor = train.TrainingSystem

    def poisoned(*args, **kwargs):
        system = ctor(*args, **kwargs)
        next(system.parameters()).register_hook(lambda g: torch.full_like(g, float("inf")))
        return system

    monkeypatch.setattr(train, "TrainingSystem", poisoned)
    monkeypatch.setattr(sys, "argv", argv + ["--steps", "4", "--resume", str(checkpoint), "--skip-nonfinite"])
    with pytest.raises(FloatingPointError, match="Three consecutive"):
        train.main()
    assert checkpoint.read_bytes() == original
    record = json.loads((out / "metrics.jsonl").read_text().splitlines()[-1])
    assert record["step"] == 2 and record["skipped_nonfinite"] == 1
    assert "loss" not in record
