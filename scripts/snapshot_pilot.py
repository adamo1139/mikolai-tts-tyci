"""Freeze a training prefix and split the prepared BlueTTS validation set by sentence."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def snapshot(source, output, count):
    if count <= 0 or output.exists():
        raise ValueError("use a positive count and a new output directory")
    if not json.loads((source / "validation.preparation.json").read_text())["complete"]:
        raise ValueError("finish preparing the validation split first")
    with (source / "validation.jsonl").open() as stream:
        heldout = [json.loads(line) for line in stream]
    by_text = sorted({row["text_hash"] for row in heldout})
    if len(by_text) < 2:
        raise ValueError("need at least two distinct held-out sentences")
    val = set(by_text[::2])
    excluded = set(by_text)
    heldout_ids = {row["id"] for row in heldout}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "snapshot"
        root.mkdir()
        counts = dict.fromkeys(("train", "validation", "test"), 0)
        with ExitStack() as stack:
            files = {}
            for split in counts:
                (root / split).mkdir()
                files[split] = stack.enter_context((root / (split + ".jsonl")).open("w"))
            def add(row, split):
                path = Path(row["path"])
                target = Path(split) / path.name
                os.link(source / path, root / target)
                files[split].write(json.dumps({**row, "path": str(target)}, ensure_ascii=False) + "\n")
                counts[split] += 1
            for row in heldout:
                add(row, "validation" if row["text_hash"] in val else "test")
            with (source / "train.jsonl").open() as stream:
                for line in stream:
                    if not line.endswith("\n"):
                        break
                    row = json.loads(line)
                    if row["text_hash"] not in excluded and row["id"] not in heldout_ids:
                        add(row, "train")
                        if counts["train"] == count:
                            break
            if counts["train"] != count:
                raise ValueError(f"only {counts['train']} eligible committed training clips")
        for split, size in counts.items():
            (root / (split + ".preparation.json")).write_text(json.dumps({"complete": True, "accepted": size}))
        root.rename(output)
    print(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=100000)
    args = parser.parse_args()
    snapshot(args.features, args.output, args.count)
