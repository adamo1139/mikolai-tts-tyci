#!/usr/bin/env bash
# Run from the Tyci checkout on rigga, in a second tmux pane.
set -euo pipefail
cd "$(dirname "$0")/.."
source ../trening/.venv/bin/activate
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=1,0,2,3,4,5,6,7
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
export NCCL_P2P_LEVEL=SYS NCCL_SHM_DISABLE=1 NCCL_CUMEM_HOST_ENABLE=0
ann=../dane/tyci_full_annotations_v1
out=../modele/tyci_full_od100k_do200k
setup="${out}_start"
mkdir -p "$setup"
exec 9>"$setup/launcher.lock"
flock -n 9 || { echo "Launcher już działa."; exit 1; }

python - "$setup" <<'PY'
import json, sys
from pathlib import Path
import torch

setup = Path(sys.argv[1])
for run in sorted(Path("../modele").glob("tyci_poziomka_206h_od76k_do150k_b4500_*"), reverse=True):
    for path in (run/"step-00100000.pt", run/"last.pt"):
        if path.is_file():
            state = torch.load(path, map_location="cpu", weights_only=True)
            if state["step"] == 100000 and "optimizer" in state and "critics" in state:
                (setup/"checkpoint.path").write_text(str(path.resolve()))
                (setup/"config.json").write_text(json.dumps(state["config"]))
                print("Checkpoint:", path, flush=True)
                sys.exit(0)
sys.exit("Brak pełnego checkpointu Tyci z kroku 100000.")
PY

python - "$ann" "$setup" <<'PY'
import json, sys
from pathlib import Path
ann, setup = map(Path, sys.argv[1:])
if not json.loads((ann/"annotations.json").read_text()).get("complete"):
    sys.exit("Adnotacja nie została zakończona.")
config = json.loads((setup/"config.json").read_text())
for split in ("train", "validation"):
    kept = dropped = 0
    tmp = ann/(split+".tyci100k.tmp")
    with (ann/(split+".jsonl")).open("rb") as src, tmp.open("wb") as dst:
        for line in src:
            row = json.loads(line)
            if 0 < len(row["tokens"]) <= config["max_tokens"] and 0 < row["frames"] <= config["max_frames"]:
                dst.write(line)
                kept += 1
            else:
                dropped += 1
    if not kept:
        sys.exit(f"Pusty split: {split}")
    tmp.replace(ann/(split+".tyci100k.jsonl"))
    print(f"{split}: {kept} klipów, {dropped} poza limitami checkpointu", flush=True)
PY

start=(--init-from "$(cat "$setup/checkpoint.path")" --new-data)
if [[ -f "$out/last.pt" ]]; then start=(--resume "$out/last.pt"); fi
torchrun --standalone --nproc_per_node=8 --log-dir "$setup/torchrun" --tee 3 \
  -m tiny_voca.train "${start[@]}" --config "$setup/config.json" \
  --train "$ann/train.tyci100k.jsonl" --validation "$ann/validation.tyci100k.jsonl" \
  --output "$out" --device cuda --no-cache --avg-every 50 \
  --batch-frames 4500 --max-batch 16 --learning-rate 0.0003 --warmup 1 --lr-half-life 0 \
  --teacher-hold 0 --teacher-ramp 1 --teacher-final 0 --gan-start 8000 --gan-ramp 3000 --gan-ratio 6 \
  --steps 200000 --max-seconds 604800 --log-every 10 --save-every 1000 --keep-every 3000 \
  --wandb mikolai --wandb-name tyci-full-100k-200k
