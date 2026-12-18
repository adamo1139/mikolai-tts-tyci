"""From-scratch training on validated durations. Running this starts paid compute.

There is no learned aligner and no alignment loss: token durations come from
the annotation layer and must cover the acoustic frames exactly. The waveform
discriminators and the auxiliary mel head are training-only. No model or data
downloads and no infrastructure management happen here.
"""

import argparse
import faulthandler
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, nullcontext
import uuid
import io
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from . import fft_trace, fft_blocks
from .compact import compact_audio
from .config import CHECKPOINT_FORMAT, Config
from .data import PreparedClipCache, AnnotatedDataset, BucketSampler, collate, finish_batch, pad_batch
from .critic_graphs import CriticGraphs, generator_losses, paired_loss
from .losses import Discriminators, SpectralLoss, discriminator_loss, masked_mean
from .model import Attention, TinyVoca, rotate_qk
from .text import frontend_fingerprint, frontend_identity
from .thermal import Thermostat

WEIGHTS = {"duration": 1.0, "pause": 1.0, "pitch": 2.0, "pitch_spread": 2.0, "voicing": 1.0, "energy": 1.0, "mel_head": 2.0,
           "stft": 2.0, "mel": 10.0}
SEMITONES = 12 / math.log(2)


def console_metrics(record):
    """Keep the flat console JSON readable without rounding stored metrics."""
    def scalar(value):
        if isinstance(value, float) and math.isfinite(value):
            number = f"{value:.5f}".rstrip("0").rstrip(".")
            return "0" if number == "-0" else number
        return json.dumps(value)

    return "{" + ", ".join(f"{json.dumps(k)}: {scalar(v)}" for k, v in record.items()) + "}"


def plan_opus_batches(train, next_batch, batch_size, available, cache, fallback_cache, db):
    batches, states, ready, missing, paths = [], [], {}, {}, {}
    packed = getattr(train, "packed", None)
    queued, recovered = set(), {}
    sampled = 0
    while len(batches) < available:
        batch, state = next_batch()
        batches.append(batch)
        states.append(state)
        sampled += len(batch)
        new_paths = set()
        for index in batch:
            if index in ready or index in missing:
                continue
            item = cache.lookup(index) if cache is not None else None
            if item is not None:
                ready[index] = item
                if not cache.targets_only or "wave" in item:
                    continue
            if packed is not None:
                missing[index] = None
                if packed.is_opus(index):
                    paths[index] = index
                    new_paths.add(index)
                continue
            row = train.rows[index]
            missing[index] = row
            if row["path"].endswith(".npy"):
                path = Path(row["audio_path"])
                if path.suffix.lower() in (".ogg", ".opus"):
                    paths[index] = path
                    new_paths.add(path)
        new_paths.difference_update(queued, recovered)
        if packed is None:
            recovered.update(fallback_cache.lookup(db, list(new_paths)))
        queued.update(new_paths.difference(recovered))
        if not queued or len(queued) >= batch_size or sampled >= 2 * batch_size:
            break
    return batches, states, ready, missing, paths, recovered


def prepared_opus_stream(train, next_batch, steps, workers, cache, device, fallback_cache, batch_size, readers, resident_queue=None):
    """One sampler trajectory per rank, with sequential output and cross-group Opus prefetch."""
    from .audio import stream_opus

    plans = deque()
    packed = getattr(train, "packed", None)
    with closing(fallback_cache.connect()) if packed is None else nullcontext() as db:
        def add_plan():
            nonlocal steps
            plan = plan_opus_batches(train, next_batch, batch_size, steps, cache, fallback_cache, db)
            steps -= len(plan[0])
            plans.append(plan)
            return plan

        def requests(first):
            plan = first
            while True:
                paths, waves = plan[-2:]
                needed = dict.fromkeys(path for path in paths.values() if path not in waves)
                if not needed:
                    return  # Drain cached batches without unbounded sampler lookahead.
                for path in needed:
                    yield waves, path
                if not steps:
                    return
                plan = add_plan()

        while plans or steps:
            first = plans[0] if plans else add_plan()
            stream = (packed.decode(device, requests(first), batch_size, resident_queue) if packed is not None
                      else stream_opus(device, requests(first), fallback_cache, db, batch_size, readers, resident_queue))
            with closing(stream) as decoded:
                while plans:
                    batches, states, ready, missing, paths, waves = plans[0]
                    needs_decode = any(path not in waves for path in paths.values())

                    def prepare(index):
                        pcm = waves[paths[index]] if index in paths else None
                        if packed is not None:
                            return packed.item(index, pcm)
                        row = missing[index]
                        if index in ready:
                            audio = compact_audio(row, train.config, pcm, defer_resample=train.fused_opus_resample)
                            return {**ready[index], **audio}
                        item = train.prepare_item(index, pcm, row=row)
                        return cache.store(index, item) if cache is not None else item

                    # A plan can straddle two CUDA launches. Drop consumed
                    # views promptly so they cannot pin the previous launch.
                    last_use = {idx: n for n, batch in enumerate(batches) for idx in batch}
                    last_load = {path: idx for idx, path in paths.items()}
                    for n, (batch, state) in enumerate(zip(batches, states)):
                        needed = [i for i in dict.fromkeys(batch) if i in missing]
                        for index in needed:
                            if index in paths:
                                while paths[index] not in waves:
                                    next(decoded)
                        # The decoder already runs off the training thread. Avoid
                        # one Future per clip when target preparation is serial.
                        prepared = workers.map(prepare, needed) if workers else map(prepare, needed)
                        ready.update(zip(needed, prepared))
                        for index in needed:
                            del missing[index]
                            path = paths.get(index)
                            if path is not None and last_load[path] == index:
                                del waves[path]
                        output = [ready[i] for i in batch]
                        for index in batch:
                            if last_use[index] == n:
                                ready.pop(index, None)
                        yield output, state
                        del output
                    waves.clear()
                    ready.clear()
                    plans.popleft()
                    if not plans and steps and needs_decode:
                        # Advance across an exact launch boundary if the backend did
                        # not request the next group before yielding the last PCM.
                        next(decoded, None)


def masked_std(value, mask):
    """Standard deviation per row over the masked positions, [B]."""
    count = mask.sum(1).clamp_min(1)
    mean = (value * mask).sum(1) / count
    return (((value - mean[:, None]).square() * mask).sum(1) / count + 1e-8).sqrt()


class TrainingSystem(nn.Module):
    def __init__(self, config, *, amp_bf16=False):
        super().__init__()
        self.amp_bf16 = amp_bf16
        self.model = TinyVoca(config)
        self.mel_head = nn.Linear(config.channels, config.n_mels)   # auxiliary, not exported
        self.spectral = SpectralLoss(config.sample_rate)

    def objective(self, batch, teacher_probability, weights=WEIGHTS, random_phase=True, *, validated=False, padded_rows=False):
        """Loss on full utterances. Returns ``(loss, terms, auxiliary)``.

        ``teacher_probability`` is the per-utterance chance that the acoustic
        decoder is conditioned on recorded pitch/voicing/energy; otherwise it
        gets the model's own (detached) predictions, exactly as at inference.
        The oscillator always follows the recorded pitch here, because the
        waveform target does.
        """
        m, c = self.model, self.model.config
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp_bf16 and self.training):
            hidden, token_mask = m.encode(batch["tokens"], batch["stress"], batch["token_lengths"], batch["speakers"], validated=validated)
            output = m.duration(hidden, token_mask).float()
        # Length is learned only where a token has frames; whether a pause-capable
        # token has any is a separate yes/no target.
        active = batch["frame_lengths"] > 0 if padded_rows else None
        valid_tokens = token_mask & active[:, None] if padded_rows else token_mask
        present = batch["durations"] > 0
        duration = masked_mean((output[..., 0] - torch.log1p(batch["durations"].float())).square(), valid_tokens & present)
        pausable = valid_tokens & ~m.phone_tokens[batch["tokens"]]
        pause = masked_mean(F.binary_cross_entropy_with_logits(output[..., 1], present.float(), reduction="none"), pausable)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp_bf16 and self.training):
            frames, frame_mask, lengths = m.expand(hidden, batch["durations"], token_mask, batch["speakers"],
                                                validated_size=batch["prosody"].shape[1] if validated else None)
        if not validated and not torch.equal(lengths, batch["frame_lengths"]):
            raise ValueError("durations do not sum to the acoustic frame count")
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp_bf16 and self.training):
            prosody_hidden, prediction = m.predict_prosody(frames, frame_mask)
        # Keep a valid attention key in each dummy row throughout the model.
        decode_mask = frame_mask
        if padded_rows:
            frame_mask = frame_mask & active[:, None]
        prediction, target = prediction.float(), batch["prosody"]
        trusted = batch["pitch_trusted"]
        # Recorded pitch counts fully; interpolated stretches only keep the curve continuous.
        pitch = masked_mean((prediction[..., 0] - target[..., 0]).abs(), frame_mask * (trusted + 0.1 * (1 - trusted)))
        # An absolute-error fit alone predicts a flatter contour than people speak
        # (about three quarters of the recorded spread on held-out text). Match each
        # utterance's pitch spread as well, the classic global-variance correction.
        sung = frame_mask * target[..., 1] * trusted
        enough = (sung.sum(1) >= 10).float()
        predicted_spread, recorded_spread = masked_std(prediction[..., 0], sung), masked_std(target[..., 0], sung)
        pitch_spread = masked_mean((predicted_spread - recorded_spread).abs(), enough)
        voicing = masked_mean(F.binary_cross_entropy_with_logits(prediction[..., 1], target[..., 1], reduction="none"), frame_mask)
        energy = masked_mean((prediction[..., 2] - target[..., 2]).abs(), frame_mask)
        teacher = torch.rand(len(lengths), device=lengths.device) < teacher_probability
        condition = torch.where(teacher[:, None, None], target, m.hard_prosody(prediction.detach()))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp_bf16 and self.training):
            acoustic = m.decode(prosody_hidden, condition.to(prosody_hidden.dtype), decode_mask)
            mel_prediction = self.mel_head(acoustic).float()
        mel_target = (batch["mel"] - c.mel_mean) / c.mel_scale
        mel_head = masked_mean((mel_prediction - mel_target).abs().mean(-1), frame_mask)
        phase = 2 * math.pi * torch.rand(len(lengths), device=lengths.device) if random_phase else None
        wave = m.vocoder(acoustic, m.frequency(target[..., 0]), lengths, phase=phase)
        stft, mel = self.spectral(wave, batch["wave"], batch["frame_lengths"] * c.hop, active)

        def row_mean(values):
            return masked_mean(values, active) if padded_rows else values.mean()

        terms = dict(duration=duration, pause=pause, pitch=pitch, pitch_spread=pitch_spread, voicing=voicing, energy=energy,
                     mel_head=mel_head)
        auxiliary_loss = sum(weights[name] * value for name, value in terms.items())
        reconstruction = weights["stft"] * stft + weights["mel"] * mel
        loss = auxiliary_loss + reconstruction
        terms.update(stft=stft, mel=mel)
        with torch.no_grad():
            voiced = sung
            predicted = m.durations_from_output(output, token_mask, batch["tokens"])
            predicted_frames = predicted.sum(1)
            pause_frames = (batch["durations"] * pausable).sum().clamp_min(1)
            terms.update(
                base_loss=loss.detach(), teacher_fraction=row_mean(teacher.float()),
                pitch_error_semitones=SEMITONES * masked_mean((prediction[..., 0] - target[..., 0]).abs(), voiced),
                pitch_spread_ratio=masked_mean(predicted_spread / recorded_spread.clamp_min(1e-3), enough),
                voicing_accuracy=masked_mean(((prediction[..., 1] > 0) == target[..., 1].bool()).float(), frame_mask),
                pause_accuracy=masked_mean(((output[..., 1] > 0) == present).float(), pausable),
                pause_length_ratio=(predicted * pausable).sum() / pause_frames,
                duration_length_ratio=row_mean(predicted_frames / lengths),
                duration_length_error=row_mean((predicted_frames - lengths).abs() / lengths))
        return loss, terms, {"wave": wave, "reconstruction": reconstruction, "auxiliary_loss": auxiliary_loss}


def crops(fake, real, lengths, size, count, *, shortest=None):
    """Aligned random windows [B*count, size] from generated and recorded audio,
    plus the sample indices they cover ([B, count*size])."""
    size = min(size, int(lengths.min()) if shortest is None else shortest)
    start = (torch.rand(len(lengths), count, device=fake.device) * (lengths[:, None] - size + 1)).long()
    index = (start[..., None] + torch.arange(size, device=fake.device)).flatten(1)
    return fake.gather(1, index).view(-1, size), real.gather(1, index).view(-1, size), index


def learning_rate(step, base, warmup, half_life, start=0):
    """Linear warm-up from start, with optional exponential decay (0 disables decay)."""
    warmed = base * min(1.0, (step - start + 1) / max(warmup, 1))
    return warmed if half_life == 0 else warmed * 0.5 ** (step / half_life)


def teacher_probability(step, hold, ramp, final, until=None):
    """1 while the prosody predictor is still poor, then down to ``final``."""
    if until is not None and step >= until:
        return 0.0
    return 1.0 if step < hold else max(final, 1.0 - (1.0 - final) * (step - hold) / max(ramp, 1))


def parse_gan_schedule(value):
    """Each boundary counts completed updates, just like --gan-start."""
    phases = []
    for pair in value.split(","):
        try:
            boundary, ratio = pair.split(":")
            boundary, ratio = int(boundary), float(ratio)
        except ValueError:
            raise argparse.ArgumentTypeError("expected STEP:RATIO pairs separated by commas") from None
        if boundary < 0 or (phases and boundary <= phases[-1][0]):
            raise argparse.ArgumentTypeError("GAN boundaries must be nonnegative and strictly increasing")
        if not math.isfinite(ratio) or ratio < 0:
            raise argparse.ArgumentTypeError("GAN ratios must be finite and nonnegative")
        phases.append((boundary, ratio))
    return phases


def gan_ratio_at(recipe, step):
    if recipe["gan_start"] is None or step < recipe["gan_start"]:
        return None
    for boundary, ratio in reversed(recipe.get("gan_schedule", ())):
        if step >= boundary:
            return ratio
    if "gan_change_step" in recipe and step >= recipe["gan_change_step"]:
        return recipe["gan_late_ratio"]
    return recipe["gan_ratio"]


def restore_adamw(optimizer, saved):
    # Optimizer.load_state_dict otherwise reinstates the checkpoint's kernel
    # flags. Set them before loading so Adam's step tensors land on the right device.
    for source, target in zip(saved["param_groups"], optimizer.param_groups, strict=True):
        source["fused"] = target["fused"]
        source["foreach"] = target["foreach"]
    optimizer.load_state_dict(saved)


def clip_checked(module, limit, async_check, *, skip_nonfinite=False, loss=None, stage=None, step=None):
    if skip_nonfinite:
        # Inspect the original gradients before any in-place scaling. Only one
        # host check, as in the synchronous error_if_nonfinite=True path.
        params = [p for p in module.parameters() if p.grad is not None]
        norm = nn.utils.get_total_norm([p.grad for p in params])
        if not (torch.isfinite(norm) & torch.isfinite(loss.detach())).item():
            bad = [name for name, p in module.named_parameters()
                   if p.grad is not None and not torch.isfinite(p.grad).all().item()]
            print(json.dumps(dict(event="skipped_nonfinite", rank=int(os.environ.get("RANK", 0)),
                                  step=step + 1, stage=stage, loss=str(loss.detach().item()),
                                  grad_norm=str(norm.item()), bad_grad_count=len(bad),
                                  bad_grad_names=bad[:8])), file=sys.stderr, flush=True)
            module.zero_grad(set_to_none=True)
            return None
        nn.utils.clip_grads_with_norm_(params, limit, norm)
        return norm
    norm = nn.utils.clip_grad_norm_(module.parameters(), limit, error_if_nonfinite=not async_check)
    if async_check:
        # Enqueued on the optimizer stream before step(). A failure is fatal
        # to this CUDA context and can surface at a later synchronization.
        torch._assert_async(torch.isfinite(norm), "Non-finite training gradient norm")
    return norm


def optimize_step(system, critics, optimizer, critic_optimizer, batch, step, recipe, *,
                  metric_window=None, graphs=None, shortest=None,
                  paired_critics=False, critic_graphs=None, fused_matching=False, async_check=False,
                  skip_nonfinite=False):
    weights = recipe["weights"]
    start = (recipe.get("branched_from") or {}).get("step", 0)
    for group in optimizer.param_groups:
        group["lr"] = learning_rate(step, recipe["learning_rate"], recipe["warmup"], recipe["lr_half_life"], start)
    optimizer.zero_grad(set_to_none=True)
    probability = teacher_probability(step, recipe["teacher_hold"], recipe["teacher_ramp"], recipe["teacher_final"], recipe.get("teacher_until"))
    replay = graphs.run(system, batch, probability, weights) if graphs is not None else None
    if replay is None:
        loss, metrics, auxiliary = system.objective(batch, probability, weights, validated=metric_window is not None)
    else:
        loss, terms = replay
        metrics = terms.copy()
    ratio = gan_ratio_at(recipe, step)
    if ratio is not None:
        for group in critic_optimizer.param_groups:
            group["lr"] = learning_rate(step, recipe["learning_rate"], 1, recipe["lr_half_life"], start)
        wave = auxiliary["wave"]
        fake, real, index = crops(wave, batch["wave"], batch["frame_lengths"] * system.model.config.hop,
                                  recipe["crop_samples"], recipe["crops"], shortest=shortest)
        critic_optimizer.zero_grad(set_to_none=True)
        chunked = critic_graphs is not None and critic_graphs.accepts(fake)
        if chunked:
            d_loss = critic_graphs.backward_d(real, fake)
        else:
            real_inputs = critics.prepare_inputs(real)
            fake_inputs = critics.prepare_inputs(fake)
            # Input transforms are weight-independent. Keep the fake STFT graph for G only.
            with nn.utils.parametrize.cached():
                if paired_critics:
                    d_loss = paired_loss(critics, [torch.cat((r, f.detach())) for r, f in zip(real_inputs, fake_inputs)])
                else:
                    d_loss = discriminator_loss(critics.evaluate(real_inputs),
                                                critics.evaluate([x.detach() for x in fake_inputs]))
            d_loss.backward()
        if clip_checked(critics, 10, async_check, skip_nonfinite=skip_nonfinite,
                        loss=d_loss, stage="discriminator", step=step) is None:
            # Keep the reduction schema identical even for a one-step window.
            metrics.update(dict.fromkeys(("discriminator", "adversarial", "feature_matching", "gan_scale", "gan_ratio")))
            return step_metrics(metrics, batch, metric_window, loss, None, skip_nonfinite)
        critic_optimizer.step()
        critics.requires_grad_(False)
        try:
            if chunked:
                adversarial, matching, crop_gradient = critic_graphs.backward_g(real, fake)
                gan_gradient = torch.autograd.grad(fake, wave, crop_gradient)[0]
            else:
                adversarial, matching = generator_losses(critics, real_inputs, fake_inputs, fused=fused_matching)
            gan = adversarial + recipe["feature_matching"] * matching
            # The crop gather backward sums contributions from overlapping windows.
            reconstruction_gradient = torch.autograd.grad(auxiliary["reconstruction"], wave)[0]
            if not chunked:
                gan_gradient = torch.autograd.grad(gan, wave)[0]
            ramp = min(1.0, (step - recipe["gan_start"] + 1) / max(recipe["gan_ramp"], 1))
            scale = (ratio * ramp * reconstruction_gradient.gather(1, index).norm() / gan_gradient.gather(1, index).norm().clamp_min(1e-12))
            scale = scale.clamp(max=recipe["gan_scale_max"]).detach()
            loss = loss + scale * gan
            metrics.update(discriminator=d_loss, adversarial=adversarial, feature_matching=matching,
                           gan_scale=scale, gan_ratio=scale.new_full((), ratio))
            # The two waveform gradients were already computed for the adaptive scale.
            # Inject their full sum so overlapping crops keep their accumulated gradient.
            wave_gradient = reconstruction_gradient + scale * gan_gradient
            torch.autograd.backward((auxiliary["auxiliary_loss"], wave), (None, wave_gradient))
        finally:
            critics.requires_grad_(True)
    elif replay is None:
        with torch.cuda.nvtx.range("training/backward") if fft_trace.active else nullcontext():
            loss.backward()
    grad = clip_checked(system, recipe["grad_clip"], async_check, skip_nonfinite=skip_nonfinite,
                        loss=loss, stage="generator", step=step)
    if grad is not None:
        optimizer.step()
    return step_metrics(metrics, batch, metric_window, loss, grad, skip_nonfinite)


def step_metrics(metrics, batch, metric_window, loss, grad, skip_nonfinite):
    metrics.update(loss=loss.detach(), grad_norm=grad)
    if grad is None:
        metrics = dict.fromkeys(metrics, loss.new_zeros(()))
    metrics["frames"] = batch["frame_lengths"].sum()
    host = {"utterances": len(batch["frame_lengths"])}
    if skip_nonfinite:
        host["skipped_nonfinite"] = int(grad is None)
    packed = torch.stack([value.detach() for value in metrics.values()])
    if metric_window is not None:
        # Keep the original metric order and sum in double precision like Python.
        keys = tuple(metrics)
        if keys in metric_window:
            metric_window[keys].add_(packed)
        else:
            metric_window[keys] = packed.double()
        return host
    values = packed.tolist()
    result = dict(zip(metrics, values))
    result["frames"] = int(result["frames"])
    result.update(host)
    return result


def atomic_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def export_model(model, path, step, annotation=None):
    atomic_save({"format_version": CHECKPOINT_FORMAT, "config": model.config.to_dict(), "step": step,
                 "frontend": {**frontend_identity(), "fingerprint": frontend_fingerprint()}, "annotation": annotation,
                 "model": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, path)


def load_compatible(module, state):
    """Load weights for a branched run. A tensor that grew (same rank, every
    dimension at least as large) keeps the old values in its leading block and
    its fresh initialisation elsewhere. Returns what was not an exact copy."""
    current = module.state_dict()
    report = {"grown": [], "new": [], "dropped": sorted(set(state) - set(current))}
    for name, tensor in current.items():
        if name not in state:
            report["new"].append(name)
        elif state[name].shape == tensor.shape:
            current[name] = state[name]
        elif state[name].ndim == tensor.ndim and all(a <= b for a, b in zip(state[name].shape, tensor.shape)):
            merged = tensor.clone()
            merged[tuple(slice(0, size) for size in state[name].shape)] = state[name]
            current[name] = merged
            report["grown"].append(name)
        else:
            raise ValueError(f"cannot branch: {name} changed shape from {tuple(state[name].shape)} to {tuple(tensor.shape)}")
    module.load_state_dict(current)
    return report


def balanced_indices(dataset, limit):
    """Stable round-robin over voices, independent of manifest order."""
    groups = defaultdict(list)
    for i, row in enumerate(dataset.rows):
        groups[row["speaker"]].append(i)
    limit = min(max(limit, len(groups)), len(dataset.rows))
    selected = []
    for offset in range(limit):
        for voice in sorted(groups):
            if offset < len(groups[voice]):
                selected.append(groups[voice][offset])
                if len(selected) == limit:
                    return selected
    return selected


def check_leakage(train, validation):
    # Scan the large mmap-backed manifest once. Retain at most three
    # matching examples for each validation sentence.
    validation_ids = {row["id"] for row in validation.rows}
    texts = {row["text_hash"]: [] for row in validation.rows}
    ids = set()
    for row in train.rows:
        if row["id"] in validation_ids:
            ids.add(row["id"])
        examples = texts.get(row["text_hash"])
        if examples is not None and len(examples) < 3:
            examples.append(row["id"])
    collisions = []
    for row in validation.rows:
        if row["id"] in ids or texts[row["text_hash"]]:
            collisions.append({"validation_id": row["id"], "train_ids": texts[row["text_hash"]], "text": row.get("text", "")[:160]})
            if len(collisions) == 5:
                break
    if collisions:
        raise ValueError("train/validation leakage; split by sentence/text_id across BOTH voices. Examples: " + json.dumps(collisions, ensure_ascii=False))


@torch.no_grad()
def validate(system, dataset, indices, device, weights=WEIGHTS, batch_size=8):
    """Held-out metrics on a fixed balanced subset.

    ``teacher_forced`` conditions the decoder on recorded prosody, ``predicted``
    on the model's own; both use recorded durations and pitch for the oscillator
    so the spectra are comparable with the recording. Durations, pauses, pitch
    and voicing errors are those of the free-running predictors. This is a
    training monitor; pronunciation is judged separately with ASR and by listening.
    """
    system.eval()
    order = sorted(indices, key=lambda i: dataset.lengths[i])
    totals, weight = defaultdict(float), 0
    for start in range(0, len(order), batch_size):
        batch = collate([dataset[i] for i in order[start:start + batch_size]], device)
        size = len(batch["frame_lengths"])
        for name, probability in (("teacher_forced", 1.0), ("predicted", 0.0)):
            _, metrics, _ = system.objective(batch, probability, weights, random_phase=False)
            totals[f"validation_{name}_mel"] += float(metrics["mel"]) * size
            totals[f"validation_{name}_stft"] += float(metrics["stft"]) * size
        for key in ("duration", "pause_accuracy", "pause_length_ratio", "pitch_error_semitones", "pitch_spread_ratio", "voicing_accuracy",
                    "duration_length_ratio", "duration_length_error"):
            totals["validation_" + key] += float(metrics[key]) * size
        weight += size
    system.train()
    return {key: value / weight for key, value in totals.items()}


@torch.no_grad()
def average_parameters(module, world):
    params = list(module.parameters())
    flat = torch.nn.utils.parameters_to_vector(params)
    dist.all_reduce(flat)
    flat.div_(world)
    offset = 0
    for p in params:
        p.copy_(flat[offset:offset + p.numel()].view_as(p))
        offset += p.numel()


class StallDiagnostics:
    """Keep the native traceback timer active through loader shutdown."""

    def __init__(self, resources, output, rank, timeout):
        output.mkdir(parents=True, exist_ok=True)
        self.log = resources.enter_context((output / f"stall-rank-{rank}.log").open("a", buffering=1))
        self.timeout = timeout
        self.refresh_at = 0.0
        print(f"Start {time.strftime('%Y-%m-%d %H:%M:%S')} rank={rank} pid={os.getpid()} timeout={timeout}s",
              file=self.log)
        # ExitStack runs callbacks in reverse. Cancel before closing the file,
        # after any workers registered below have been joined.
        resources.callback(faulthandler.cancel_dump_traceback_later)

    def progress(self, step=None):
        now = time.monotonic()
        marker = "preparing_loader" if step is None else f"next_step={step + 1}"
        print(f"{time.strftime('%H:%M:%S')} {marker}", file=self.log)
        # Avoid creating a new timer thread on every optimizer step.
        if now >= self.refresh_at:
            faulthandler.dump_traceback_later(self.timeout, repeat=True, file=self.log)
            self.refresh_at = now + min(15, self.timeout / 5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True, help="Annotation manifest (train.jsonl)")
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=100000)
    parser.add_argument("--batch-frames", type=int, default=9000, help="Padded acoustic frames per batch")
    parser.add_argument("--max-batch", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--lr-half-life", type=float, default=100000, help="Steps per LR halving; 0 keeps the peak LR after warm-up")
    parser.add_argument("--grad-clip", type=float, default=10.0)
    parser.add_argument("--weights", type=json.loads, default={}, help="JSON overrides for the loss weights, e.g. '{\"mel\": 5}'")
    gan = parser.add_mutually_exclusive_group()
    gan.add_argument("--gan-start", type=int, default=8000)
    gan.add_argument("--gan-schedule", type=parse_gan_schedule, metavar="STEP:RATIO,...",
                     help="Set the GAN gradient ratio after each completed-step boundary, without a ramp. "
                          "Can resume --no-gan up to and including the first boundary.")
    gan.add_argument("--no-gan", action="store_true",
                     help="Disable the discriminators entirely, including when extending a pre-GAN checkpoint")
    parser.add_argument("--gan-ratio", type=float, help="Adversarial gradient as a fraction of the reconstruction gradient at the waveform (default 0.7)")
    parser.add_argument("--gan-change-step", type=int, help="Global completed steps before switching to the late GAN ratio")
    parser.add_argument("--gan-late-ratio", type=float, help="GAN gradient ratio after --gan-change-step")
    parser.add_argument("--gan-ramp", type=int, help="Steps over which the adversarial term fades in while the critics warm up (default 3000)")
    parser.add_argument("--feature-matching", type=float, default=30.0, help="Feature-matching weight inside the adversarial term")
    parser.add_argument("--gan-scale-max", type=float, default=2000.0)
    parser.add_argument("--crop-samples", type=int, default=8192)
    parser.add_argument("--crops", type=int, default=2, help="Discriminator windows per utterance")
    parser.add_argument("--teacher-until", type=int, help="Disable teacher conditioning after this many completed steps")
    parser.add_argument("--teacher-hold", type=int, default=3000, help="Steps with recorded prosody conditioning only")
    parser.add_argument("--teacher-ramp", type=int, default=7000)
    parser.add_argument("--teacher-final", type=float, default=0.0, help="Share of utterances still conditioned on recorded prosody "
                        "after the ramp (0 = the decoder sees only what it gets at inference)")
    parser.add_argument("--subset", type=int, help="Train on the first N utterances (balanced by voice): memorisation check")
    parser.add_argument("--validation-size", type=int, default=32)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--sample-every", type=int, default=10_000,
                        help="Generate the 22 W&B listening samples every N global steps (default: 10000)")
    parser.add_argument("--keep-every", type=int, default=10000, help="Keep a numbered checkpoint at this interval and at the GAN boundary")
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261113)
    parser.add_argument("--max-seconds", type=float, default=3600, help="Wall-time cap per invocation; save and exit at a step boundary")
    parser.add_argument("--deadline-file", type=Path, help="Budget JSON with an absolute 'deadline'; training saves and exits before it")
    parser.add_argument("--deadline-margin", type=float, default=300)
    parser.add_argument("--resume", type=Path, help="Continue the same run exactly (same recipe, data and configuration)")
    parser.add_argument("--init-from", type=Path, help="Start a NEW run from another run's checkpoint with a changed recipe: "
                        "weights, step counter and already-trained critics are taken over; the data order starts fresh")
    parser.add_argument("--new-data", action="store_true", help="With --init-from: the checkpoint comes from a different annotation "
                        "run or front end (same symbol inventory)")
    parser.add_argument("--stop-file", type=Path, help="Save and exit after a step when this file appears")
    parser.add_argument("--stall-dump-seconds", type=int, default=0,
                        help="Periodically dump Python thread stacks to stall-rank-N.log if training stalls (0 disables)")
    parser.add_argument("--max-temp", type=int, default=0, help="Pause between steps while the GPU is at or above this °C (0: off)")
    parser.add_argument("--recorded-voicing", action="store_true", help="Use the pitch tracker's voicing as it is, "
                        "without marking vowel frames voiced")
    parser.add_argument("--no-preload", action="store_true", help="Load feature files lazily instead of before the first step")
    parser.add_argument("--avg-every", type=int, default=50, help="Local optimizer steps between weight averages under torchrun")
    parser.add_argument("--fft-block-rows", type=int, default=0, help="Reuse a fixed CUDA RFFT batch size (0 uses native variable shapes)")
    parser.add_argument("--nsys-steps", type=int, default=6, help="Steps captured on the rank launched with TYCI_NSYS_TRACE=1")
    parser.add_argument("--profile-steps", type=int, default=0,
                        help="After 10 warmup steps, profile this many local steps per rank and write operator timings")
    parser.add_argument("--compile-rope", action="store_true", help="Compile joint Q/K rotary embeddings during training")
    parser.add_argument("--amp-bf16", action="store_true", help="Use CUDA BF16 autocast for generator training layers")
    parser.add_argument("--cuda-prosody", action="store_true",
                        help="Prepare compact pitch, voicing and energy targets in batches on CUDA using Triton")
    parser.add_argument("--paired-critics", action="store_true", help="Batch real and fake crops for the discriminator update")
    chunks = parser.add_mutually_exclusive_group()
    chunks.add_argument("--critic-graph-crops", type=int, default=0,
                        help="CUDA graph chunk size in crop pairs (0 disables replay, implies paired critics when enabled)")
    chunks.add_argument("--critic-eager-crops", type=int, default=0,
                        help="Process crop pairs in fixed-size chunks without CUDA graphs (implies paired critics)")
    parser.add_argument("--fused-feature-matching", action="store_true", help="Use Triton for FP32 feature L1 and its gradient")
    parser.add_argument("--fused-adamw", action="store_true", help="Use CUDA fused AdamW for both optimizers")
    parser.add_argument("--async-grad-check", action="store_true", help="Check finite gradients on device (fatal CUDA assertion on failure)")
    parser.add_argument("--skip-nonfinite", action="store_true",
                        help="Skip isolated local updates with nonfinite loss or gradient norm. Abort on three consecutive skips.")
    parser.add_argument("--critic-bf16", action="store_true", help="Run CUDA discriminator convolutions in bfloat16")
    parser.add_argument("--packed-train", type=Path, help="Indexed training snapshot built by tiny_voca.pack")
    parser.add_argument("--graph-buckets", help="CUDA graph shapes, e.g. 64x640x160 or auto with --packed-train")
    parser.add_argument("--opus-cuda", action="store_true", help="Decode compact training Opus in the per-rank prefetch queue")
    parser.add_argument("--fused-opus-resample", action="store_true", help="Resample compact mono Opus for 24 kHz training in one Triton kernel per batch")
    parser.add_argument("--opus-resident-mib", type=int, default=0, help="Per-rank byte budget in MiB for retained decoder outputs (0 uses host PCM)")
    parser.add_argument("--prefetch-collate", action="store_true", help="Pad batches on a background CPU thread per rank")
    parser.add_argument("--pad-ahead", type=int, default=4,
                        help="Batches to pad ahead with --prefetch-collate, capped at --prefetch-batches (default: 4)")
    parser.add_argument("--opus-decode-batch", type=int, default=1024, choices=range(1, 2049), metavar="1..2048")
    parser.add_argument("--opus-read-workers", type=int, default=4)
    parser.add_argument("--prefetch-batches", type=int, default=1, help="Prepared batches ahead per rank")
    parser.add_argument("--clip-cache-mib", type=int, default=0, help="Bounded prepared clip cache per rank with --no-cache")
    parser.add_argument("--loader-workers", type=int, default=0,
                        help="CPU threads per rank to prepare the next batch during training (0: synchronous)")
    parser.add_argument("--no-cache", action="store_true", help="Read training features on demand without retaining them in RAM")
    parser.add_argument("--wandb", metavar="PROJECT", help="Log training and validation metrics to this W&B project")
    parser.add_argument("--wandb-name", "--wandb_name", help="Display name of the W&B run")
    args = parser.parse_args()
    if args.gan_schedule:
        if any(v is not None for v in (args.gan_ratio, args.gan_ramp, args.gan_change_step, args.gan_late_ratio)):
            parser.error("--gan-schedule replaces --gan-ratio, --gan-ramp, --gan-change-step and --gan-late-ratio")
        args.gan_start, args.gan_ratio = args.gan_schedule[0]
        args.gan_ramp = 1
    else:
        if args.gan_ratio is None:
            args.gan_ratio = 0.7
        if args.gan_ramp is None:
            args.gan_ramp = 3000
    if min(args.steps, args.batch_frames, args.max_batch, args.save_every, args.keep_every,
           args.log_every, args.sample_every, args.crops, args.gan_ramp) < 1:
        parser.error("steps, batch limits and intervals must be positive")
    if args.max_seconds <= 0 or args.learning_rate <= 0 or args.lr_half_life < 0 or not 0 <= args.teacher_final <= 1:
        parser.error("time cap and learning rate must be positive; half life must be non-negative; teacher_final in [0, 1]")
    if set(args.weights) - set(WEIGHTS) or min(args.gan_ratio, args.feature_matching, args.gan_scale_max) < 0:
        parser.error(f"--weights may only override {sorted(WEIGHTS)}; GAN settings must be non-negative")
    if args.teacher_until is not None and args.teacher_until < 0:
        parser.error("--teacher-until must be non-negative")
    if (args.gan_change_step is None) != (args.gan_late_ratio is None):
        parser.error("use --gan-change-step and --gan-late-ratio together")
    if args.no_gan:
        if args.gan_change_step is not None:
            parser.error("--no-gan cannot be combined with a late GAN phase")
        args.gan_start = None
        args.gan_ratio = 0.0
    if args.gan_change_step is not None and (args.gan_change_step < args.gan_start or args.gan_late_ratio < 0):
        parser.error("late GAN phase must start at or after --gan-start and its ratio must be non-negative")
    if not 0 <= args.critic_graph_crops <= args.crops * args.max_batch:
        parser.error("--critic-graph-crops must be between 0 and crops * max-batch")
    if not 0 <= args.critic_eager_crops <= args.crops * args.max_batch:
        parser.error("--critic-eager-crops must be between 0 and crops * max-batch")
    if args.critic_graph_crops or args.critic_eager_crops:
        args.paired_critics = True
    if args.no_gan and (args.paired_critics or args.fused_feature_matching):
        parser.error("critic optimizations require GAN training")
    if (args.critic_graph_crops or args.fused_adamw or args.fused_feature_matching or args.async_grad_check) and torch.device(args.device).type != "cuda":
        parser.error("critic graphs, fused kernels and async gradient checks require CUDA")
    if args.skip_nonfinite and args.async_grad_check:
        parser.error("--skip-nonfinite requires synchronous gradient checks, remove --async-grad-check")
    if args.skip_nonfinite and not hasattr(nn.utils, "clip_grads_with_norm_"):
        parser.error("--skip-nonfinite requires torch.nn.utils.clip_grads_with_norm_")
    if args.packed_train and not (args.cuda_prosody and args.fused_opus_resample):
        parser.error("--packed-train needs --cuda-prosody and --fused-opus-resample")
    if args.graph_buckets == "auto" and not args.packed_train:
        parser.error("--graph-buckets auto requires --packed-train")
    if args.graph_buckets and not (args.no_gan and args.fft_block_rows and torch.device(args.device).type == "cuda"):
        parser.error("--graph-buckets needs --no-gan, CUDA and positive --fft-block-rows")
    if args.opus_resident_mib < 0 or (args.opus_resident_mib and not args.fused_opus_resample):
        parser.error("--opus-resident-mib requires a nonnegative budget and --fused-opus-resample")
    if args.fused_opus_resample and not args.opus_cuda:
        parser.error("--fused-opus-resample requires --opus-cuda")
    if args.cuda_prosody and torch.device(args.device).type != "cuda":
        parser.error("--cuda-prosody requires CUDA")
    if args.opus_cuda and (not args.no_cache or not args.loader_workers or torch.device(args.device).type != "cuda"):
        parser.error("--opus-cuda needs CUDA, --no-cache and positive --loader-workers")
    if args.fft_block_rows < 0 or (args.fft_block_rows and torch.device(args.device).type != "cuda"):
        parser.error("--fft-block-rows requires a positive size and CUDA, or 0 to disable")
    if args.nsys_steps < 1:
        parser.error("--nsys-steps must be positive")
    if args.opus_read_workers < 1:
        parser.error("--opus-read-workers must be positive")
    if args.prefetch_collate and args.loader_workers < 1:
        parser.error("--prefetch-collate requires positive --loader-workers")
    if args.pad_ahead < 1:
        parser.error("--pad-ahead must be positive")
    if args.prefetch_batches < 1 or (args.prefetch_batches > 1 and not args.loader_workers):
        parser.error("prefetch depth must be positive and requires loader workers above one batch")
    if args.clip_cache_mib < 0 or (args.clip_cache_mib and not args.no_cache):
        parser.error("use a non-negative --clip-cache-mib with --no-cache")
    if args.loader_workers < 0:
        parser.error("--loader-workers must be non-negative")
    if args.stall_dump_seconds < 0:
        parser.error("--stall-dump-seconds must be nonnegative")
    if args.resume and args.init_from:
        parser.error("--init-from starts a new run; --resume continues one")

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if args.avg_every < 1:
        parser.error("--avg-every must be positive")
    if world > 1:
        cuda = torch.device(args.device).type == "cuda"
        if cuda:
            local_rank = int(os.environ["LOCAL_RANK"])
            torch.cuda.set_device(local_rank)
            args.device = f"cuda:{local_rank}"
        dist.init_process_group("nccl" if cuda else "gloo")
    try:
        with ExitStack() as resources:
            try:
                train_run(args, world, rank, resources)
            except Exception:
                if args.stall_dump_seconds:
                    print(f"[rank {rank}] exception before resource cleanup", file=sys.stderr, flush=True)
                    traceback.print_exc()
                    sys.stderr.flush()
                raise
    finally:
        if world > 1:
            dist.destroy_process_group()


def train_run(args, world, rank, resources):
    # The budget file is re-read while training so a deliberate extension (or cut) takes effect.
    budget = {"deadline": math.inf, "checked": time.time()}
    if args.deadline_file:
        budget["deadline"] = float(json.loads(args.deadline_file.read_text())["deadline"]) - args.deadline_margin

    def deadline():
        if args.deadline_file and time.time() - budget["checked"] > 30:
            budget["checked"] = time.time()
            try:
                budget["deadline"] = float(json.loads(args.deadline_file.read_text())["deadline"]) - args.deadline_margin
            except (OSError, ValueError, KeyError):
                pass    # keep the last valid deadline while the file is being rewritten
        return budget["deadline"]
    if time.time() >= deadline():
        raise SystemExit("the cloud budget deadline has passed (or is too close); not starting")
    c = Config.from_dict(json.loads(args.config.read_text())) if args.config else Config()
    if args.opus_resident_mib and c.sample_rate != 24000:
        raise ValueError("device-resident Opus requires 24 kHz training targets")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    train = AnnotatedDataset(args.train, c, cache=not args.no_cache, voiced_vowels=not args.recorded_voicing,
                             fused_opus_resample=args.fused_opus_resample, cuda_prosody=args.cuda_prosody)
    if args.packed_train:
        from .pack import PackedInputs
        train.packed = PackedInputs(args.packed_train, train)
    validation = AnnotatedDataset(args.validation, c, voiced_vowels=not args.recorded_voicing)
    check_leakage(train, validation)
    if train.annotation != validation.annotation:
        raise ValueError("train and validation manifests come from different annotation runs")
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        raise FileExistsError("output directory is not empty; use --resume or a new directory")
    pool = balanced_indices(train, args.subset) if args.subset else list(range(len(train)))
    validation_indices = balanced_indices(validation, args.validation_size)
    if not args.no_preload and not args.no_cache:
        train.preload(pool)
        if rank == 0:
            validation.preload(validation_indices)
    if (args.amp_bf16 or args.critic_bf16) and (torch.device(args.device).type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("BF16 training requires a CUDA device with bfloat16 support")
    system = TrainingSystem(c, amp_bf16=args.amp_bf16).to(args.device)
    critics = None if args.no_gan else Discriminators(bf16=args.critic_bf16).to(args.device)
    if args.compile_rope:
        compiled_rotate = torch.compile(rotate_qk, fullgraph=True, dynamic=True)
        for layer in system.model.modules():
            if isinstance(layer, Attention):
                layer.rotate_qk = compiled_rotate
    count = sum(p.numel() for p in system.model.parameters())
    if count > 5_000_000:
        raise ValueError(f"inference parameter budget exceeded: {count:,}")
    optimizer = torch.optim.AdamW(system.parameters(), fused=args.fused_adamw or None, lr=args.learning_rate, betas=(0.8, 0.99), weight_decay=0.01)
    critic_optimizer = None
    saved_critics = saved_critic_optimizer = None
    if critics is not None:
        critic_optimizer = torch.optim.AdamW(critics.parameters(), fused=args.fused_adamw or None, lr=args.learning_rate, betas=(0.8, 0.99), weight_decay=0.0)
    sampler = BucketSampler([train.lengths[i] for i in pool], args.batch_frames, args.max_batch, args.seed + rank)
    fingerprints = [train.fingerprint, validation.fingerprint]
    recipe = {key: getattr(args, key) for key in ("batch_frames", "max_batch", "learning_rate", "warmup", "lr_half_life", "grad_clip",
                                                   "gan_start", "gan_ratio", "gan_ramp", "feature_matching", "gan_scale_max",
                                                   "crop_samples", "crops", "teacher_hold", "teacher_ramp", "teacher_final",
                                                   "subset", "validation_size", "seed")}
    if args.teacher_until is not None:
        recipe["teacher_until"] = args.teacher_until
    if args.gan_change_step is not None:
        recipe.update(gan_change_step=args.gan_change_step, gan_late_ratio=args.gan_late_ratio)
    if args.gan_schedule:
        recipe["gan_schedule"] = args.gan_schedule
    recipe["voiced_vowel_targets"] = not args.recorded_voicing
    recipe["weights"] = {**WEIGHTS, **{key: float(value) for key, value in args.weights.items()}}
    if world > 1:
        recipe.update(world_size=world, avg_every=args.avg_every)
        torch.manual_seed(args.seed + rank)
        # Keep checkpoint payloads on the host while gathering independent Adam states.
        checkpoint_group = dist.new_group(backend="gloo")
    recipe["branched_from"] = None
    step = 0

    def compatible(state, what, same_data=True):
        if state.get("format_version") != CHECKPOINT_FORMAT:
            raise ValueError(f"checkpoint predates phoneme tokens and supervised durations (format < 4); it cannot be {what}")
        if same_data and (state["frontend"] != frontend_fingerprint() or state["annotation"] != train.annotation):
            raise ValueError("checkpoint was trained with a different front end or annotation run "
                             "(branch with --init-from and --new-data to fine-tune on new annotations)")
        if state["config"] != c.to_dict():
            raise ValueError("checkpoint was trained with a different model configuration")
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        compatible(state, "resumed")
        recipe["branched_from"] = state["recipe"].get("branched_from")
        previous = state["recipe"]
        if args.gan_schedule and previous["gan_start"] is None:
            if state["step"] > args.gan_start:
                raise ValueError(f"cannot start GAN after {args.gan_start} completed steps: "
                                 f"the GAN-free checkpoint already reached {state['step']}")
            # Only the future GAN policy changes. Keep all other resume checks.
            previous = previous.copy()
            for key in ("gan_start", "gan_ratio", "gan_ramp", "gan_schedule"):
                previous[key] = recipe[key]
        if args.no_gan and previous["gan_start"] is not None and state["step"] <= previous["gan_start"]:
            # Only cancel a future phase. All settings used so far must match.
            previous = previous.copy()
            for key in ("gan_start", "gan_ratio", "gan_ramp", "gan_scale_max", "feature_matching", "crop_samples", "crops"):
                previous[key] = recipe[key]
            previous.pop("gan_change_step", None)
            previous.pop("gan_late_ratio", None)
            previous.pop("gan_schedule", None)
        if state["datasets"] != fingerprints or previous != recipe:
            raise ValueError("resume recipe or dataset mismatch (use --init-from to branch a new run with a changed recipe)")
        system.load_state_dict(state["system"])
        if world > 1 and rank:
            local = torch.load(io.BytesIO(state["workers"][rank - 1]), map_location="cpu", weights_only=True)
            state.update(local)
            del local
        restore_adamw(optimizer, state["optimizer"])
        if critics is None:
            # Preserve any existing state on the host without constructing a GAN.
            saved_critics, saved_critic_optimizer = state["critics"], state["critic_optimizer"]
        elif state["critics"] is None and state["critic_optimizer"] is None and state["recipe"]["gan_start"] is None:
            # Runs started without GAN have no critics to restore. The new
            # critics were initialized with the same seed across all ranks.
            if rank == 0:
                print("Starting scheduled GAN with fresh discriminators", flush=True)
        else:
            critics.load_state_dict(state["critics"])
            restore_adamw(critic_optimizer, state["critic_optimizer"])
        sampler.load_state(state["sampler"])
        torch.set_rng_state(state["torch_rng"].cpu())
        if str(args.device).startswith("cuda") and state["cuda_rng"] is not None:
            if world > 1:
                torch.cuda.set_rng_state(state["cuda_rng"].cpu(), args.device)
            else:
                torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda_rng"]])
        step = state["step"]
    elif args.init_from:
        state = torch.load(args.init_from, map_location="cpu", weights_only=True)
        # The symbol inventory is fixed (vocabulary size is part of the configuration),
        # so a checkpoint can be fine-tuned on another annotation run or front end.
        compatible(state, "branched", same_data=not args.new_data)
        step = state["step"]
        if rank and len(state.get("workers", [])) == world - 1:
            state.update(torch.load(io.BytesIO(state["workers"][rank - 1]), map_location="cpu", weights_only=True))
        loaded = load_compatible(system, state["system"])
        # Critics that have already been trained are taken over, otherwise a branch
        # in the adversarial phase would hand full-strength gradients from untrained
        # critics to the generator. Optimizer moments are kept when no tensor changed.
        old_start = state["recipe"]["gan_start"]
        loaded["critics"] = critics is not None and old_start is not None and step > old_start
        if loaded["critics"]:
            critics.load_state_dict(state["critics"])
            restore_adamw(critic_optimizer, state["critic_optimizer"])
        loaded["optimizer"] = not loaded["grown"] and not loaded["new"] and not loaded["dropped"]
        if loaded["optimizer"]:
            restore_adamw(optimizer, state["optimizer"])
        recipe["branched_from"] = {"step": step, "recipe": state["recipe"], "datasets": state["datasets"], "loaded": loaded}
        if args.new_data:
            recipe["branched_from"].update(frontend=state["frontend"], annotation=state["annotation"])
    if args.resume or args.init_from:
        del state
    if step >= args.steps:
        raise ValueError("checkpoint already reached requested total steps")
    if world > 1:
        dist.barrier()
    run = None
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
        if args.wandb:
            import wandb
            id_path = args.output / "wandb_id.txt"
            previous_id = args.resume.parent / "wandb_id.txt" if args.resume else None
            if previous_id and previous_id.is_file():
                run_id = previous_id.read_text().strip()
            else:
                run_id = uuid.uuid4().hex[:12]
            run = resources.enter_context(wandb.init(
                project=args.wandb, name=args.wandb_name or args.output.name, id=run_id,
                resume="allow", dir=str(args.output.resolve()),
                config={"model": c.to_dict(), "recipe": recipe, "world_size": world,
                        "train_utterances": len(pool), "datasets": fingerprints, "target_steps": args.steps}))
            temp_id = id_path.with_suffix(".tmp")
            temp_id.write_text(run.id + "\n")
            temp_id.replace(id_path)
            run.define_metric("step")
            run.define_metric("*", step_metric="step")
        (args.output / "config.json").write_text(json.dumps(c.to_dict(), indent=2) + "\n")
        (args.output / "recipe.json").write_text(json.dumps({**recipe, "annotation": train.annotation, "frontend": frontend_fingerprint(),
                                                             "train_utterances": len(pool), "datasets": fingerprints}, indent=2) + "\n")
        print(json.dumps({"inference_parameters": count, "training_only_parameters": sum(p.numel() for p in system.mel_head.parameters())
                          + (sum(p.numel() for p in critics.parameters()) if critics is not None else 0),
                          "train_utterances": len(pool), "start_step": step, "gan_start": args.gan_start,
                          "paired_critics": args.paired_critics, "critic_graph_crops": args.critic_graph_crops,
                          "critic_eager_crops": args.critic_eager_crops,
                          "fused_feature_matching": args.fused_feature_matching, "fused_adamw": args.fused_adamw,
                          "async_grad_check": args.async_grad_check, "skip_nonfinite": args.skip_nonfinite,
                          "gan_schedule": args.gan_schedule, "critic_bf16": args.critic_bf16,
                          "sample_every": args.sample_every if args.wandb else None,
                          "cuda_prosody": args.cuda_prosody, "graph_buckets": args.graph_buckets,
                          "fft_block_rows": args.fft_block_rows, "compile_rope": args.compile_rope, "amp_bf16": args.amp_bf16, "branched": bool(args.init_from), "resumed": bool(args.resume)}), flush=True)
    start = time.monotonic()
    system.train()

    committed_sampler = None

    def snapshot():
        cuda_rng = None
        if str(args.device).startswith("cuda"):
            cuda_rng = torch.cuda.get_rng_state(args.device) if world > 1 else torch.cuda.get_rng_state_all()
        local = {"optimizer": optimizer.state_dict(),
                 "critic_optimizer": critic_optimizer.state_dict() if critic_optimizer is not None else saved_critic_optimizer,
                 "sampler": sampler.state() if committed_sampler is None else committed_sampler, "torch_rng": torch.get_rng_state(), "cuda_rng": cuda_rng}
        workers = []
        if world > 1:
            stream = io.BytesIO()
            if rank:
                torch.save(local, stream)
            gathered = [None] * world if rank == 0 else None
            dist.gather_object(stream.getvalue(), gathered, dst=0, group=checkpoint_group)
            if rank:
                return None
            workers = gathered[1:]
        return {"format_version": CHECKPOINT_FORMAT, "config": c.to_dict(), "frontend": frontend_fingerprint(),
                "annotation": train.annotation, "step": step, "datasets": fingerprints, "recipe": recipe,
                "system": system.state_dict(), "critics": critics.state_dict() if critics is not None else saved_critics,
                "workers": workers, **local}
    if step == args.gan_start and not args.resume:
        state = snapshot()
        if rank == 0:
            atomic_save(state, args.output / f"step-{step:08d}.pt")
    window, window_steps, window_start = defaultdict(float), 0, time.monotonic()
    consecutive_skips = 0
    abort_nonfinite = False
    cpu_start = time.process_time()
    critic_graphs = None
    chunk_size = args.critic_graph_crops or args.critic_eager_crops
    if chunk_size:
        critic_graphs = CriticGraphs(critics, chunk_size, args.crop_samples, args.feature_matching,
                                     fused=args.fused_feature_matching, capture=bool(args.critic_graph_crops))
    graphs = None
    if args.graph_buckets:
        from .graphs import TrainingGraphs, recommend_bucket
        spec = args.graph_buckets
        if spec == "auto":
            spec, fraction = recommend_bucket(sampler, train.packed, pool, c)
            if rank == 0:
                print(f"CUDA graph bucket {spec}, estimated coverage {fraction:.1%}", flush=True)
        graphs = TrainingGraphs(spec, c, args.max_batch)
    metric_window = {}
    diagnostics = None
    if args.stall_dump_seconds:
        diagnostics = StallDiagnostics(resources, args.output, rank, args.stall_dump_seconds)
        diagnostics.progress()
    thermostat = Thermostat(args.max_temp, log=lambda message: print(json.dumps({"thermal": message}, ensure_ascii=False), flush=True))
    loader = resources.enter_context(ThreadPoolExecutor(args.loader_workers)) if args.loader_workers else None

    clip_cache = (PreparedClipCache(train, args.clip_cache_mib * 2**20, targets_only=bool(args.opus_resident_mib))
                  if args.clip_cache_mib and not args.packed_train else None)
    samples = train if clip_cache is None else clip_cache

    resident = None
    if args.opus_resident_mib:
        from .resident_opus import ResidentQueue
        resident = ResidentQueue(args.opus_resident_mib * 2**20)
        resources.callback(resident.close)
    decoder = device_index = None
    if args.opus_cuda:
        device_index = torch.cuda.current_device()
        # CUDA's current device is thread-local. Bind the worker before CuPy
        # saves its previous device, so closing the generator never restores
        # a different rank's GPU (typically device 0).
        decoder = resources.enter_context(ThreadPoolExecutor(
            1, initializer=torch.cuda.set_device, initargs=(device_index,)))
    from .audio import OpusFallbackCache
    fallback_cache = OpusFallbackCache(train.root, c) if decoder and not args.packed_train else None
    pending = deque()

    def next_batch():
        return [pool[i] for i in sampler.next()], sampler.state()

    if decoder:
        if rank == 0:
            source = f"pack={args.packed_train}" if args.packed_train else f"read_workers={args.opus_read_workers}"
            print(f"Opus CUDA per rank: batch_size={args.opus_decode_batch}, {source}, continuous input", flush=True)
        target_workers = loader if args.loader_workers > 1 else None
        opus_batches = prepared_opus_stream(train, next_batch, args.steps - step, target_workers, clip_cache, device_index,
                                      fallback_cache, args.opus_decode_batch, args.opus_read_workers, resident)
        # SQLite and the CuPy stream context belong to this executor's thread.
        resources.callback(lambda: decoder.submit(opus_batches.close).result())

    def resolve_items(job):
        if decoder:
            return job.result()[0]
        return [future.result() for future in job]

    # Only the process launched under Nsight Systems enables these annotations.
    nsight = os.environ.get("TYCI_NSYS_TRACE") == "1"
    trace_range = torch.cuda.nvtx.range if nsight else lambda name: nullcontext()

    def pad_pending(job):
        items = resolve_items(job)
        with trace_range("pad_next_batch_cpu"):
            return pad_batch(items)

    pad_worker = resources.enter_context(ThreadPoolExecutor(1)) if args.prefetch_collate else None
    padded_jobs = deque()
    pad_depth = min(args.pad_ahead, args.prefetch_batches) if pad_worker else 0

    def fill_queue(consumed_step):
        target = min(args.prefetch_batches, args.steps - consumed_step)
        while len(pending) < target:
            if decoder:
                pending.append((decoder.submit(next, opus_batches), None))
            else:
                batch, state = next_batch()
                pending.append(([loader.submit(samples.__getitem__, i) for i in batch], state))
        # Cover the front of the same queue. Padding must never advance the
        # sampler or retain decoded groups beyond the existing prefetch depth.
        while len(padded_jobs) < min(pad_depth, target):
            job, _ = pending[len(padded_jobs)]
            padded_jobs.append(pad_worker.submit(pad_pending, job))

    if args.fft_block_rows:
        widths = [c.n_fft, c.synth_fft, c.noise_fft, system.spectral.mel[0]]
        widths.extend(fft for fft, _ in system.spectral.resolutions)
        fft_blocks.warm_plans(args.device, widths, args.fft_block_rows)
        resources.callback(fft_blocks.block_rows.reset, fft_blocks.block_rows.set(args.fft_block_rows))
    prefill_seconds = None
    if loader:
        prefill_start = time.monotonic()
        fill_queue(step)
        if pad_worker:
            # Start with one batch in reserve. Charge this once to the first
            # window's elapsed time, separately from waits inside the loop.
            prime = min(2, len(padded_jobs))
            for i in range(prime):
                padded_jobs[i].result()
            prefill_seconds = time.monotonic() - prefill_start
            if rank == 0:
                print(console_metrics({"pad_ahead": pad_depth, "primed_batches": prime,
                                       "rank0_prefill_seconds": prefill_seconds}), flush=True)
    profile_start = step + 10
    profiler = None
    stop_requested = False
    while step < args.steps:
        if diagnostics:
            diagnostics.progress(step)
        paused = thermostat()                       # cooling time counts neither as training time nor in the speed figures
        start += paused
        window_start += paused
        if nsight and step == profile_start:
            torch.cuda.cudart().cudaProfilerStart()
            fft_trace.active = True
        if args.profile_steps > 0 and step == profile_start:
            activities = [torch.profiler.ProfilerActivity.CPU]
            if torch.device(args.device).type == "cuda":
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            profiler = torch.profiler.profile(activities=activities)
            profiler.start()
        wait_start = time.monotonic()
        if loader:
            job, committed_sampler = pending.popleft()
            batch_ready = job.done() if decoder else all(future.done() for future in job)
            result_start = time.monotonic()
            if pad_worker:
                next_padded = padded_jobs.popleft()
                padded_ready = next_padded.done()
                with trace_range("wait_for_padded_batch"):
                    padded = next_padded.result()
                del next_padded
            else:
                items = resolve_items(job)
            if decoder:
                committed_sampler = job.result()[1]
            del job
            result_seconds = time.monotonic() - result_start
            fill_queue(step + 1)
        else:
            items = [samples[pool[i]] for i in sampler.next()]
        data_wait = time.monotonic() - wait_start
        with trace_range("transfer_and_mel"):
            if not pad_worker:
                padded = pad_batch(items)
            # Read the crop bound before H2D. Fetching a CUDA scalar after
            # the forward pass would block the host on every GAN update.
            shortest = None
            if critics is not None and step >= args.gan_start:
                shortest = int(padded[0]["frame_lengths"].min()) * c.hop
            batch = finish_batch(padded, args.device)
            del padded
        compute_start = time.monotonic()
        with trace_range("optimize_step"):
            metrics = optimize_step(system, critics, optimizer, critic_optimizer, batch, step, recipe,
                                    metric_window=metric_window, graphs=graphs, shortest=shortest,
                                    paired_critics=args.paired_critics, critic_graphs=critic_graphs,
                                    fused_matching=args.fused_feature_matching, async_check=args.async_grad_check,
                                    skip_nonfinite=args.skip_nonfinite)
        consecutive_skips = consecutive_skips + 1 if metrics.get("skipped_nonfinite") else 0
        abort_nonfinite |= consecutive_skips >= 3
        if critic_graphs is not None:
            metrics["critic_graph_replay_fraction"] = float(critic_graphs.replayed)
        if graphs is not None:
            metrics["graph_replay_fraction"] = float(graphs.replayed)
        if args.profile_steps:
            metrics["profile_collate_host_seconds"] = compute_start - wait_start - data_wait
            metrics["profile_optimize_seconds"] = time.monotonic() - compute_start
        if loader:
            metrics["prefetch_ready_fraction"] = float(batch_ready)
            metrics["prefetch_result_seconds"] = result_seconds
        if pad_worker:
            metrics["padded_batch_ready_fraction"] = float(padded_ready)
        metrics["data_wait_seconds"] = data_wait
        if resident is not None:
            metrics["opus_resident_peak_mib"] = resident.peak_bytes / 2**20
            metrics["opus_resident_fraction"] = resident.resident_clips / max(1, resident.resident_clips + resident.spilled_clips)
        if clip_cache is not None:
            metrics.update(clip_cache.stats())
        step += 1
        if nsight and step == min(profile_start + args.nsys_steps, args.steps):
            torch.cuda.synchronize()
            fft_trace.active = False
            torch.cuda.cudart().cudaProfilerStop()
        for key, value in metrics.items():
            window[key] += value
        window_steps += 1
        elapsed = time.monotonic() - start
        stop_requested = (stop_requested or elapsed >= args.max_seconds or step == args.steps or time.time() >= deadline()
                          or (args.stop_file is not None and args.stop_file.exists()))
        retain = step == args.gan_start or step % args.keep_every == 0
        scheduled_save = step % args.save_every == 0 or retain
        sample_due = bool(args.wandb) and step % args.sample_every == 0
        log_due = step % args.log_every == 0 or sample_due
        # All ranks enter on the same global steps. Latch local stop requests until then.
        sync_due = step % args.avg_every == 0 or log_due or scheduled_save or step == args.steps
        should_stop = stop_requested if world == 1 else False
        sync_start = time.monotonic() if args.profile_steps and sync_due else None
        if world > 1 and sync_due:
            # Propagate fatal errors on the existing stop collective before
            # averaging or overwriting the last known good checkpoint.
            stop = torch.tensor(2 if abort_nonfinite else int(stop_requested), device=args.device)
            dist.all_reduce(stop, op=dist.ReduceOp.MAX)
            code = stop.item()
            should_stop = bool(code)
            abort_nonfinite = code == 2
        if abort_nonfinite and (world == 1 or sync_due):
            raise FloatingPointError("Three consecutive nonfinite updates on a rank. See skipped_nonfinite in stderr.")
        save = scheduled_save or should_stop
        if world > 1 and (step % args.avg_every == 0 or save):
            average_parameters(system, world)
            if critics is not None and step > args.gan_start:
                average_parameters(critics, world)
        if profiler is not None and (step >= profile_start + args.profile_steps or should_stop):
            profiler.stop()
            timings = profiler.key_averages()
            report = timings.table(sort_by="self_cpu_time_total", row_limit=20)
            if torch.device(args.device).type == "cuda":
                report += "\n" + timings.table(sort_by="self_cuda_time_total", row_limit=20)
            path = args.output / f"profile-step-{step}-rank-{rank}.txt"
            path.write_text(report)
            profiler = None
        if log_due or save:
            if str(args.device).startswith("cuda"):
                torch.cuda.synchronize()
            now = time.monotonic()
            seconds = now - window_start
            if args.profile_steps and step <= profile_start + args.profile_steps + 5 * args.log_every:
                profile_record = dict(step=step, rank=rank, steps=window_steps, seconds=seconds,
                                      loader=window["data_wait_seconds"], collate_host=window["profile_collate_host_seconds"],
                                      optimize=window["profile_optimize_seconds"], last_sync=now-sync_start)
                with (args.output / f"profile-rank-{rank}.jsonl").open("a") as stream:
                    stream.write(json.dumps(profile_record) + "\n")
            # Schema may gain GAN metrics halfway through a reporting window.
            device_sums = {}
            for keys, values in metric_window.items():
                for key, value in zip(keys, values.unbind()):
                    device_sums[key] = device_sums[key] + value if key in device_sums else value
            metric_window.clear()
            names = sorted(device_sums)
            # Process CPU time covers each rank's training and loader threads.
            window["cpu_seconds"] = time.process_time() - cpu_start
            if prefill_seconds is not None:
                window["prefill_seconds"] = prefill_seconds
                prefill_seconds = None
            host_names = sorted(window)
            totals = torch.cat((torch.stack([device_sums[key] for key in names]),
                                torch.tensor([window[key] for key in host_names], dtype=torch.float64, device=args.device)))
            if world > 1:
                dist.all_reduce(totals)
            record = dict(zip(names + host_names, totals.tolist()))
            attempts = world * window_steps
            valid = attempts - record.get("skipped_nonfinite", 0)
            for key in names:
                if key != "frames":
                    if valid:
                        record[key] /= valid
                    else:
                        del record[key]
            for key in host_names:
                if key not in ("utterances", "cpu_seconds", "skipped_nonfinite"):
                    record[key] /= attempts
            if "prefill_seconds" in record:
                record["prefill_seconds"] *= window_steps
            audio_seconds = record["frames"] * c.hop / c.sample_rate
            record["cpu_seconds_per_1000_audio"] = 1000 * record.pop("cpu_seconds") / audio_seconds
            record.update(step=step, elapsed_seconds=elapsed, steps_per_second=window_steps / max(seconds, 1e-9),
                          audio_seconds_per_second=audio_seconds / max(seconds, 1e-9),
                          learning_rate=optimizer.param_groups[0]["lr"])
            if save and rank == 0:
                record.update(validate(system, validation, validation_indices, args.device, recipe["weights"]))
            if save:
                state = snapshot()
            if save and rank == 0:
                atomic_save(state, args.output / "last.pt")
                export_model(system.model, args.output / "inference.pt", step, train.annotation)
                if retain:
                    atomic_save(state, args.output / f"step-{step:08d}.pt")
            if rank == 0:
                with (args.output / "metrics.jsonl").open("a") as stream:
                    stream.write(json.dumps(record) + "\n")
                if run is not None:
                    if sample_due:
                        from .listening import listening_samples
                        run.log({**record, **listening_samples(system.model)})
                    else:
                        run.log(record)
                print(console_metrics(record), flush=True)
            window, window_steps, window_start = defaultdict(float), 0, time.monotonic()
            cpu_start = time.process_time()
        if should_stop:
            if world > 1:
                # gather_object only transfers state. Let rank 0 publish the
                # final checkpoint, export and metrics before any worker exits.
                dist.barrier(group=checkpoint_group)
            break


if __name__ == "__main__":
    main()
