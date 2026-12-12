"""Shape-bounded replay of the GAN-free objective and its backward pass."""
from collections import Counter

import torch


def recommend_bucket(sampler, packed, pool, config, samples=1024):
    """Estimate a single useful shape without advancing training or reading audio."""
    from .data import BucketSampler

    probe = BucketSampler(sampler.lengths, sampler.frame_budget, sampler.max_batch, 42, sampler.pool)
    histogram = Counter()
    for _ in range(samples):
        indices = probe.next()
        f = max(probe.lengths[i] for i in indices)
        t = max(packed.token_count(pool[i]) for i in indices)
        histogram[len(indices), f, t] += 1
    # Search nearby batch sizes and aligned frame counts, keeping token padding
    # local to each candidate. Prefer shapes with little extra attention work.
    scores, coverage, tokens = Counter(), Counter(), Counter()
    for (b, f, t), count in histogram.items():
        for rows in range(b, min(sampler.max_batch, int(b * 1.15)) + 1):
            width = min((f + 7) // 8 * 8, config.max_frames)
            while width <= config.max_frames and rows * width <= 1.15 * b * f:
                shape = (rows, width)
                scores[shape] += count * (b*f*f) / (rows*width*width)
                coverage[shape] += count
                tokens[shape] = max(tokens[shape], t)
                width += 8
    if not scores:
        raise ValueError("no aligned CUDA graph bucket fits the sampled training batches")
    shape = max(scores, key=scores.get)
    width = min(config.max_tokens, (tokens[shape]+7)//8*8)
    return f"{shape[0]}x{shape[1]}x{width}", coverage[shape] / samples


def parse_buckets(spec, config, max_batch):
    try:
        shapes = [tuple(map(int, part.split("x"))) for part in spec.split(",")]
    except ValueError:
        raise ValueError("expected graph buckets like 64x640x160,48x832x192") from None
    if not 1 <= len(shapes) <= 4 or any(len(shape) != 3 or min(shape) < 1 for shape in shapes):
        raise ValueError("provide 1 to 4 positive batch x frames x tokens graph buckets")
    if any(b > max_batch or f > config.max_frames or t > config.max_tokens for b, f, t in shapes):
        raise ValueError("graph bucket exceeds batch or model limits")
    return sorted(set(shapes), key=lambda s: (s[0]*s[1], s[0]*s[2]))


def select_bucket(shapes, batch):
    b, f = batch["prosody"].shape[:2]
    t = batch["tokens"].shape[1]
    return next((s for s in shapes if b <= s[0] and f <= s[1] and t <= s[2]
                 and s[0]*s[1] <= 1.15*b*f), None)


def stage(batch, shape, hop, buffers):
    """Keep inputs at fixed addresses. Dummy rows have one valid attention key."""
    size, frames, tokens = shape
    widths = dict(tokens=tokens, durations=tokens, stress=tokens, prosody=frames,
                  mel=frames, wave=frames*hop, pitch_trusted=frames)
    for name in (*widths, "token_lengths", "frame_lengths", "speakers"):
        source = batch[name]
        if name not in buffers:
            target = (size, widths[name], *source.shape[2:]) if name in widths else (size,)
            buffers[name] = source.new_empty(target)
        dest = buffers[name]
        if dest.shape != source.shape:
            dest.zero_()
        if name in widths:
            dest[:len(source), :source.shape[1]].copy_(source)
        else:
            dest[:len(source)].copy_(source)
    n = len(batch["frame_lengths"])
    if n < size:
        buffers["token_lengths"][n:].fill_(1)
        buffers["durations"][n:, 0].fill_(1)
    # Zero original frame length identifies the dummy rows in every loss.
    return buffers


class TrainingGraphs:
    """The first matching step warms the side stream, the second captures it."""

    def __init__(self, spec, config, max_batch):
        self.shapes = parse_buckets(spec, config, max_batch)
        self.hop = config.hop
        self.stream = torch.cuda.Stream()
        self.entries = {}
        self.replayed = False

    def run(self, system, batch, probability, weights):
        self.replayed = False
        shape = select_bucket(self.shapes, batch)
        if shape is None:
            return None
        entry = self.entries.setdefault(shape, {})
        if entry.get("disabled"):
            return None
        if entry.get("warm") and "graph" not in entry:
            # The captured pool stays allocated even when larger eager batches
            # arrive. Leave space for another eager peak and decoder activity.
            free, _ = torch.cuda.mem_get_info()
            available = free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
            if available < 2 * torch.cuda.max_memory_allocated() + 2**30:
                print(f"Skipping CUDA graph {shape} due to limited free memory", flush=True)
                entry.clear()
                entry["disabled"] = True
                return None
        static = stage(batch, shape, self.hop, entry.setdefault("inputs", {}))
        if "teacher" not in entry:
            entry["teacher"] = batch["wave"].new_empty(())
        teacher = entry["teacher"].fill_(probability)

        def evaluate():
            loss, terms, _ = system.objective(static, teacher, weights, validated=True, padded_rows=True)
            loss.backward()
            return loss.detach(), {k: v.detach() for k, v in terms.items()}

        if "graph" not in entry:
            current = torch.cuda.current_stream()
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream):
                if not entry.get("warm"):
                    result = evaluate()
                    entry["warm"] = True
                    current.wait_stream(self.stream)
                    return result
                graph = torch.cuda.CUDAGraph()
                # CuPy may be decoding the next group on another thread.
                with torch.cuda.graph(graph, stream=self.stream, capture_error_mode="thread_local"):
                    result = evaluate()
                entry.update(graph=graph, outputs=result, grads=tuple(p.grad for p in system.parameters()))
            current.wait_stream(self.stream)
        # zero_grad(set_to_none=True) clears Python references. Captured backward
        # writes fresh gradients into its own fixed addresses on each replay.
        for param, grad in zip(system.parameters(), entry["grads"], strict=True):
            param.grad = grad
        entry["graph"].replay()
        self.replayed = True
        return entry["outputs"]
