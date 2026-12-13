"""Recover a single completed step on CPU after training was interrupted during shutdown."""
import argparse
import os
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile

import torch

from tiny_voca.config import CHECKPOINT_FORMAT, Config
from tiny_voca.infer import load_model
from tiny_voca.model import TinyVoca
from tiny_voca.text import frontend_fingerprint
from tiny_voca.train import export_model


def extract(path, step):
    # torch.load does not check the ZIP payload CRC. A leftover .tmp must
    # pass the same checks as a published file before we use any weights.
    with zipfile.ZipFile(path) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"bad CRC in {bad}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["step"] != step:
        raise ValueError(f"contains step {state['step']}, wanted {step}")
    if state["format_version"] != CHECKPOINT_FORMAT:
        raise ValueError("unsupported checkpoint format")
    if "system" in state:
        fingerprint = state["frontend"]
        weights = {k.removeprefix("model."): v for k, v in state["system"].items() if k.startswith("model.")}
    else:
        fingerprint = state["frontend"]["fingerprint"]
        weights = state["model"]
    if fingerprint != frontend_fingerprint():
        raise ValueError("front end does not match this code")
    model = TinyVoca(Config.from_dict(state["config"]))
    model.load_state_dict(weights, strict=True)
    if any(not torch.isfinite(t).all() for t in model.state_dict().values()):
        raise ValueError("model contains non-finite weights")
    return model, state.get("annotation")


def recover(run, step):
    output = run / f"inference-{step:08d}.pt"
    if output.exists():
        extract(output, step)
        print(f"Already verified: {output}")
        return output
    names = ("inference.pt", f"step-{step:08d}.pt", "last.pt")
    for name in (*names, *(name + ".tmp" for name in names)):
        path = run / name
        if not path.is_file():
            continue
        try:
            model, annotation = extract(path, step)
        except (OSError, ValueError, RuntimeError, EOFError, KeyError, pickle.UnpicklingError, zipfile.BadZipFile) as error:
            print(f"Skipping {name}: {error}")
            continue
        # Do not replace last.pt, inference.pt or any training .tmp file.
        with TemporaryDirectory(dir=run) as tmp:
            candidate = Path(tmp) / output.name
            export_model(model, candidate, step, annotation)
            load_model(candidate)
            os.link(candidate, output)
        print(f"Verified step {step} from {name}, exported {output}")
        return output
    raise FileNotFoundError(f"No valid checkpoint for step {step} in {run}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--step", type=int, required=True)
    args = parser.parse_args()
    try:
        recover(args.run, args.step)
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from None
