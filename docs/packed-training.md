# Packed Opus training and CUDA Graphs

These options are independent except for automatic shape selection. They do not change the checkpoint recipe, the 50-step averaging interval, the sampler, or the optimizer. Keep the original annotations and validation files. The loader still validates both manifests and checks for overlap at startup.

## Build once on rigga

Use the same virtual environment and `opus_gpu` version as the existing CUDA loader. The packer uses CPU only. It reads mono Opus packets and compact NumPy features, checks them, and writes one indexed snapshot. Ogg files that require soundfile get a stored 24 kHz waveform. Check the estimated total against free space before building.

```bash
cd /media/nvme_2tb/maked/audio/syntezujemy_polska_mowe/mikolai-tts-tyci &&
git pull --ff-only &&
source ../trening/.venv/bin/activate &&
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" &&
out=../modele/tyci_full_od287k_do350k_b40000_bs64_bez_gan_20261211_145130 &&
ann=../dane/tyci_full_annotations_v1 &&
python -m tiny_voca.pack --estimate --config "$out/config.json" \
  --train "$ann/train.tyci100k.jsonl" --output ../dane/tyci_full_pack_v1
```

In the same shell, run the build. The 12 GiB reserve is an example for leaving checkpoint space. Other writers can still consume disk space.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
nice -n 10 python -m tiny_voca.pack --config "$out/config.json" \
  --train "$ann/train.tyci100k.jsonl" --output ../dane/tyci_full_pack_v1 \
  --workers 4 --reserve-gib 12 --resume
```

Progress commits every 2,048 clips and at completion. Repeat the build command after an interruption. Only a completed pack is accepted for training. If source audio or features change in place, build a new directory. The pack tracks the manifest and configuration, without rehashing source files at startup.

## Resume on eight cards

Stop the previous trainer cleanly before resuming the same output. This example keeps the existing GAN-free recipe. The packed reader prefetches one compressed group on one thread per rank. It bypasses the per-clip cache and the ordinary Ogg reader pool.

```bash
cd /media/nvme_2tb/maked/audio/syntezujemy_polska_mowe/mikolai-tts-tyci &&
source ../trening/.venv/bin/activate &&
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" &&
export CUDA_VISIBLE_DEVICES=1,0,2,3,4,5,6,7 &&
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONUNBUFFERED=1 &&
export NCCL_P2P_LEVEL=SYS NCCL_SHM_DISABLE=1 NCCL_CUMEM_HOST_ENABLE=0 &&
out=../modele/tyci_full_od287k_do350k_b40000_bs64_bez_gan_20261211_145130 &&
ann=../dane/tyci_full_annotations_v1 &&
torchrun --standalone --nproc_per_node=8 --log-dir "$out/torchrun" --tee 3 \
  -m tiny_voca.train --resume "$out/last.pt" --config "$out/config.json" \
  --train "$ann/train.tyci100k.jsonl" --validation "$ann/validation.tyci100k.jsonl" \
  --packed-train ../dane/tyci_full_pack_v1 --graph-buckets auto \
  --output "$out" --device cuda --amp-bf16 --cuda-prosody --fft-block-rows 8192 \
  --no-cache --loader-workers 1 --prefetch-batches 16 --prefetch-collate --pad-ahead 4 \
  --clip-cache-mib 0 --opus-cuda --opus-decode-batch 1024 \
  --fused-opus-resample --opus-resident-mib 1536 \
  --avg-every 50 --batch-frames 40000 --max-batch 64 \
  --learning-rate 0.0006 --warmup 1 --lr-half-life 0 \
  --teacher-hold 0 --teacher-ramp 1 --teacher-final 0 \
  --no-gan --steps 450000 --max-seconds 604800 \
  --log-every 50 --save-every 1000 --keep-every 3000 --sample-every 10000 \
  --wandb mikolai --wandb-name "$(basename "$out")"
```

## Measure the effect

Compare `cpu_seconds_per_1000_audio`, `audio_seconds_per_second`, and `data_wait_seconds` over several steady-state windows. Test the pack alone by omitting `--graph-buckets auto`. To switch back to file loading, omit both options and restore the previous clip cache and reader counts.

Automatic mode probes 1,024 batches with a separate sampler and selects one common shape. The first matching step warms up, the second captures and replays. The graph covers the forward pass, losses and backward. Clipping, optimizer steps, averaging, validation and saving remain eager. `graph_replay_fraction` reports the share of training steps replayed across ranks. A shape mismatch, over 15% extra padded frames, or insufficient estimated capture headroom keeps the batch eager. A graph reserves extra VRAM. Drop the graph flag if VRAM is tight or throughput regresses.

Manual shapes use batch size, frame count and token count, e.g. `--graph-buckets 64x640x160,48x832x192`. Each shape has its own memory pool. Empty rows are masked out of losses and metrics. Extra padding can change random draws for noise, phase and dropout, so graph training may diverge numerically from the eager run.

## Resume with scheduled GAN ratios

For the 400k–500k phase, use the same packed training command with the following changes.

- Remove `--no-gan` and `--graph-buckets auto`. Graph replay only covers GAN-free training.
- Set `--steps 500000` and use `--critic-bf16` on BF16-capable CUDA devices.
- Add `--gan-schedule 400000:0.1,410000:0.5,420000:1,430000:2,450000:5`.

The first number of each pair counts completed updates. A GAN-free checkpoint at or before 400,000 is eligible. The first discriminator update is 400,001. Resuming again requires the same schedule. Existing discriminator weights and Adam state are restored when present. A checkpoint with no discriminator state gets newly initialized critics.

Each ratio takes effect immediately. The schedule replaces the start, ratio, ramp and late-change flags. The trainer logs the requested waveform gradient ratio as `gan_ratio` and the adaptive loss multiplier as `gan_scale`. The latter depends on the gradient norms and the scale cap. Every active phase trains all critics, even at 0.1.

## Reduce CPU work during GAN training

These flags can be added to a GAN training command, including an existing
`--resume` command. The optimizer moments, global step and GAN schedule
remain in the checkpoint. To return to the original execution path, omit
these flags on the next resume.

```bash
  --critic-graph-crops 16 --fused-feature-matching \
  --fused-adamw --async-grad-check
```

- `--paired-critics` alone batches real and detached generated audio in the
  discriminator update. It works because the critics have no batch statistics.
- `--critic-graph-crops 16` enables paired scoring and two CUDA graphs. Each
  graph handles 16 pairs of crops at a time. With two crops per utterance and
  64 utterances, each graph runs eight times. A mask excludes any padding from
  both the losses and gradients. One discriminator optimizer step separates the
  two phases, so feature matching always sees updated weights. The generator's
  frame budget and the number of updates per batch stay unchanged.
- `--fused-feature-matching` uses Triton to compute weighted mean absolute
  differences and their gradients with FP32 arithmetic, including for BF16 inputs.
- `--fused-adamw` selects fused CUDA AdamW for both networks even when loading
  a checkpoint written with another AdamW implementation.
- `--async-grad-check` checks both gradient norms on the GPU before applying
  each update. A nonfinite norm triggers a fatal CUDA assertion that can surface
  at the next synchronization. Restart from a valid checkpoint after such an
  error. Omit this flag to get synchronous errors during debugging.

The first chunk warms each graph and the next captures it. Short audio that
reduces the crop width below `--crop-samples` uses eager paired scoring.
`critic_graph_replay_fraction` measures the fraction of training steps with
graph replay. Compare `cpu_seconds_per_1000_audio` and
`audio_seconds_per_second` after warm-up over equal windows of training.
Graph pools reserve GPU memory. Try 8 pairs if 16 is too large, or drop
`--critic-graph-crops` and use `--paired-critics` alone. Leave
`--graph-buckets` off during GAN training.
