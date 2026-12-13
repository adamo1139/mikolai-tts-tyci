import math
import torch
from .fft_blocks import centered_stft
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm


def masked_mean(value, mask):
    return (value * mask).sum() / mask.sum().clamp_min(1)


def magnitude(wave, fft, hop, window):
    spectrum = centered_stft(wave.float(), fft, hop, window, "spectral_loss/stft")
    # sqrt(re^2 + im^2 + eps): finite gradient at exact zeros (padding, silence).
    return torch.addcmul(spectrum.real.square(), spectrum.imag, spectrum.imag).add(1e-9).sqrt()


def mel_filterbank(sample_rate, fft, n_mels):
    """Slaney-scale triangular filters with area normalisation, [n_mels, bins]."""
    step, knee, slope = 200.0 / 3, 1000.0, math.log(6.4) / 27

    def to_hz(mel):
        return torch.where(mel < knee / step, mel * step, knee * torch.exp((mel - knee / step) * slope))
    top = knee / step + math.log(sample_rate / 2 / knee) / slope if sample_rate / 2 > knee else sample_rate / 2 / step
    points = to_hz(torch.linspace(0, top, n_mels + 2, dtype=torch.float64))
    bins = torch.linspace(0, sample_rate / 2, fft // 2 + 1, dtype=torch.float64)
    rising = (bins[None] - points[:-2, None]) / (points[1:-1] - points[:-2])[:, None]
    falling = (points[2:, None] - bins[None]) / (points[2:] - points[1:-1])[:, None]
    weights = torch.minimum(rising, falling).clamp_min(0) * (2.0 / (points[2:] - points[:-2]))[:, None]
    return weights.float()


class SpectralLoss(nn.Module):
    """Multi-resolution STFT and log-mel distances over whole utterances.

    Frames whose centre lies beyond an utterance's length are masked, so padded
    batches give the same value as the utterances would alone. No parameters.
    """

    def __init__(self, sample_rate, resolutions=((512, 128), (1024, 256), (2048, 512)), mel=(1024, 256, 80)):
        super().__init__()
        self.resolutions, self.mel = tuple(resolutions), tuple(mel)
        for fft in {fft for fft, _ in self.resolutions} | {self.mel[0]}:
            self.register_buffer(f"window_{fft}", torch.hann_window(fft), persistent=False)
        self.register_buffer("filters", mel_filterbank(sample_rate, self.mel[0], self.mel[2]), persistent=False)

    def log_mel(self, wave):
        fft, hop, _ = self.mel
        return torch.log((self.filters @ magnitude(wave, fft, hop, getattr(self, f"window_{fft}"))).clamp_min(1e-5))

    def forward(self, predicted, target, lengths, active=None):
        total = predicted.new_zeros((), dtype=torch.float32)
        mel_inputs = None
        for fft, hop in self.resolutions:
            window = getattr(self, f"window_{fft}")
            p, t = magnitude(predicted, fft, hop, window), magnitude(target, fft, hop, window)
            if (fft, hop) == self.mel[:2]:
                mel_inputs = p, t
            mask = (torch.arange(p.shape[-1], device=p.device)[None] * hop < lengths[:, None]).float()[:, None]
            logarithmic = ((p.clamp_min(1e-5).log() - t.clamp_min(1e-5).log()).abs() * mask).sum() / (mask.sum() * p.shape[1]).clamp_min(1)
            # Spectral convergence per utterance; the floor keeps silent input finite.
            convergence = (((p - t).square() * mask).sum((1, 2)) + 1e-9).sqrt() / (t.square() * mask).sum((1, 2)).sqrt().clamp_min(1.0)
            total = total + logarithmic + (convergence.mean() if active is None else masked_mean(convergence, active))
        hop = self.mel[1]
        if mel_inputs is None:
            p, t = self.log_mel(predicted), self.log_mel(target)
        else:
            p, t = (torch.log((self.filters @ spectrum).clamp_min(1e-5)) for spectrum in mel_inputs)
        mask = (torch.arange(p.shape[-1], device=p.device)[None] * hop < lengths[:, None]).float()[:, None]
        mel = ((p - t).abs() * mask).sum() / (mask.sum() * p.shape[1]).clamp_min(1)
        return total / len(self.resolutions), mel


class PeriodDiscriminator(nn.Module):
    def __init__(self, period, channels=(1, 32, 96, 192, 384)):
        super().__init__()
        self.period = period
        self.layers = nn.ModuleList(weight_norm(nn.Conv2d(a, b, (5, 1), (3, 1), (2, 0))) for a, b in zip(channels[:-1], channels[1:]))
        self.output = weight_norm(nn.Conv2d(channels[-1], 1, (3, 1), padding=(1, 0)))

    def prepare_input(self, wave):
        wave = F.pad(wave, (0, (-wave.shape[-1]) % self.period))
        return wave.reshape(wave.shape[0], 1, -1, self.period)

    def forward(self, wave):
        return self.evaluate(self.prepare_input(wave))

    def evaluate(self, x, features_only=False):
        features = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.1)
            features.append(x)
        return (None if features_only else self.output(x)), features


class SpectrogramDiscriminator(nn.Module):
    def __init__(self, fft, hop, channels=32):
        super().__init__()
        self.fft, self.hop = fft, hop
        self.register_buffer("window", torch.hann_window(fft), persistent=False)
        self.layers = nn.ModuleList([
            weight_norm(nn.Conv2d(1, channels, (3, 9), padding=(1, 4))),
            weight_norm(nn.Conv2d(channels, channels, (3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(channels, channels, (3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(channels, channels, (3, 9), stride=(1, 2), padding=(1, 4))),
            weight_norm(nn.Conv2d(channels, channels, (3, 3), padding=(1, 1))),
        ])
        self.output = weight_norm(nn.Conv2d(channels, 1, (3, 3), padding=(1, 1)))

    def prepare_input(self, wave):
        return magnitude(wave, self.fft, self.hop, self.window).transpose(1, 2)[:, None]   # [B,1,frames,bins]

    def forward(self, wave):
        return self.evaluate(self.prepare_input(wave))

    def evaluate(self, x, features_only=False):
        features = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.1)
            features.append(x)
        return (None if features_only else self.output(x)), features


class Discriminators(nn.Module):
    """Training-only waveform critics. Never included in an inference export."""

    def __init__(self, periods=(2, 3, 5, 7, 11), resolutions=((512, 128), (1024, 256), (2048, 512)), *, bf16=False):
        super().__init__()
        self.bf16 = bf16
        self.networks = nn.ModuleList([PeriodDiscriminator(p) for p in periods]
                                      + [SpectrogramDiscriminator(fft, hop) for fft, hop in resolutions])

    def forward(self, wave):
        return self.evaluate(self.prepare_inputs(wave))

    def prepare_inputs(self, wave):
        return [network.prepare_input(wave) for network in self.networks]

    def evaluate(self, inputs, features_only=False):
        if self.bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return [net.evaluate(x, features_only) for net, x in zip(self.networks, inputs)]
        return [net.evaluate(x, features_only) for net, x in zip(self.networks, inputs)]


def _crop_mean(value, weights):
    if weights is None:
        return value.mean()
    return (value.flatten(1).mean(1) * weights).sum()


def discriminator_loss(real, fake, weights=None):
    return sum(_crop_mean((r.float()-1).square(), weights) + _crop_mean(f.float().square(), weights)
               for (r, _), (f, _) in zip(real, fake)) / len(real)


def generator_gan_loss(real, fake, weights=None, *, fused=False):
    adversarial = sum(_crop_mean((f.float()-1).square(), weights) for f, _ in fake) / len(fake)
    if fused:
        from .feature_matching import feature_l1
        if weights is None:
            rows = len(fake[0][0])
            weights = fake[0][0].new_full((rows,), 1 / rows, dtype=torch.float32)
    def distance(f, r):
        if fused:
            return feature_l1(f, r, weights)
        if weights is None:
            return F.l1_loss(f.float(), r.detach().float())
        return _crop_mean((f.float() - r.detach().float()).abs(), weights)

    matching = sum(distance(f, r) for (_, rs), (_, fs) in zip(real, fake) for r, f in zip(rs, fs))
    return adversarial, matching / sum(len(fs) for _, fs in fake)
