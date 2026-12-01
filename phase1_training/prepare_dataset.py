"""Split data/raw into train/val and augment the training set.

    python phase1_training/prepare_dataset.py
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from tqdm import tqdm

from defect.augment import augment_image
from defect.config import DEFAULT_CLASSES, ROOT, load_classes
from defect.data import group_images, list_images, read_image, split_groups, write_png

MANIFEST = "manifest.json"


def check_output(source: Path, output: Path, overwrite: bool) -> None:
    """Never delete anything this script did not create."""
    source, output = source.resolve(), output.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise SystemExit("--output and --source must not contain each other")
    if output.exists() and any(output.iterdir()):
        if not overwrite:
            raise SystemExit(f"{output} is not empty. Use --overwrite to rebuild it.")
        if not (output / MANIFEST).is_file():
            raise SystemExit(f"{output} has no {MANIFEST}, so it will not be deleted.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--classes", type=Path, default=DEFAULT_CLASSES)
    parser.add_argument("--val-split", type=float, default=0.3)
    parser.add_argument("--max-count", type=int, default=1500,
                        help="training images per class after augmentation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not 0 < args.val_split < 1:
        parser.error("--val-split must be between 0 and 1")

    classes = load_classes(args.classes).training
    items = []
    for cls in classes:
        images = list_images(args.source / cls)
        if len(images) < 2:
            raise SystemExit(f"Class {cls!r} needs at least 2 images in {args.source / cls}")
        items += [(cls, path) for path in images]
    check_output(args.source, args.output, args.overwrite)

    for _, path in items:
        read_image(path)  # fail before writing anything
    train, val = split_groups(group_images(items), args.val_split, args.seed)

    if args.output.exists():
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True)
    manifest = {"seed": args.seed, "val_split": args.val_split, "max_count": args.max_count, "classes": {}}
    # Written first so an interrupted run can still be rebuilt with --overwrite.
    (args.output / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    rng = np.random.default_rng(args.seed)
    for cls in classes:
        record = {}
        for subset, chosen in (("train", train), ("val", val)):
            folder = args.output / subset / cls
            folder.mkdir(parents=True)
            paths = sorted((p for c, p in chosen if c == cls), key=lambda p: p.as_posix())
            for path in paths:
                name = path.relative_to(args.source / cls).as_posix().replace("/", "__")
                shutil.copy2(path, folder / name)
            record[subset] = [p.relative_to(args.source).as_posix() for p in paths]
        originals = [args.source / name for name in record["train"]]
        if not originals or not record["val"]:
            print(f"warning: {cls} has {len(originals)} train and {len(record['val'])} val images "
                  "because its images are linked to each other or to other classes")
        if not originals:
            raise SystemExit(f"No training images left for {cls}")
        needed = max(0, args.max_count - len(originals))
        for i in tqdm(range(needed), desc=cls, disable=needed == 0):
            path = originals[i % len(originals)]  # use every original equally often
            write_png(args.output / "train" / cls / f"aug_{i:05d}_{path.stem}.png",
                      augment_image(read_image(path), rng))
        record["augmented"] = needed
        manifest["classes"][cls] = record
        print(f"{cls}: {len(originals)} train originals, {needed} augmented, {len(record['val'])} val")
        if len(record["val"]) < 5:
            print(f"  warning: only {len(record['val'])} validation images; metrics will be unreliable")

    (args.output / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Dataset written to {args.output}")


if __name__ == "__main__":
    main()
