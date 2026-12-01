"""Image loading, preprocessing and the train/validation split."""
import hashlib
import random
import re
from pathlib import Path

import cv2
import numpy as np

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_SCREENSHOT = re.compile(r"screenshot \d{4}-\d{2}-\d{2} \d{6}", re.IGNORECASE)


def list_images(folder: Path) -> list[Path]:
    """All images below `folder`, in a stable order."""
    return sorted(
        (p for p in Path(folder).rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda p: p.as_posix(),
    )


def read_image(path: Path) -> np.ndarray:
    """Read as 3-channel BGR. Works with non-ASCII Windows paths."""
    buffer = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR) if buffer.size else None
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image


def write_png(path: Path, image: np.ndarray) -> None:
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"Cannot encode image: {path}")
    buffer.tofile(str(path))


def preprocess(image: np.ndarray, img_size: int) -> np.ndarray:
    """BGR uint8 -> normalised CHW float32. Used by both training and inference."""
    image = cv2.resize(image, (img_size, img_size), interpolation=cv2.INTER_AREA)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return ((image - MEAN) / STD).transpose(2, 0, 1)


def group_images(items: list[tuple[str, Path]]) -> list[list[tuple[str, Path]]]:
    """Group (class, path) items that must stay on the same side of the split.

    Images are linked if their bytes are identical, or if they share a screenshot
    timestamp filename (likely crops of one source image). Other filenames such as
    `1.png` are numbered per class, so they are not linked across classes.
    """
    parent = list(range(len(items)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen: dict[str, int] = {}
    for i, (_, path) in enumerate(items):
        keys = ["sha:" + hashlib.sha256(path.read_bytes()).hexdigest()]
        if _SCREENSHOT.match(path.stem):
            keys.append("name:" + path.stem.lower())
        for key in keys:
            if key in seen:
                parent[find(i)] = find(seen[key])
            else:
                seen[key] = i

    groups: dict[int, list[tuple[str, Path]]] = {}
    for i, item in enumerate(items):
        groups.setdefault(find(i), []).append(item)
    return list(groups.values())


def split_groups(groups, val_split: float, seed: int):
    """Seeded split by group. Returns (train_items, val_items).

    Rare classes are served first. A group only moves to validation if every class
    in it still keeps at least one training group.
    """
    order = list(range(len(groups)))
    random.Random(seed).shuffle(order)
    classes = [sorted({cls for cls, _ in group}) for group in groups]
    totals: dict[str, int] = {}
    for group in groups:
        for cls, _ in group:
            totals[cls] = totals.get(cls, 0) + 1
    train_groups = {cls: sum(cls in c for c in classes) for cls in totals}
    val_counts = dict.fromkeys(totals, 0)
    val: set[int] = set()

    for cls in sorted(totals, key=lambda c: (totals[c], c)):
        quota = max(1, round(totals[cls] * val_split))
        for i in order:
            if val_counts[cls] >= quota:
                break
            if i in val or cls not in classes[i]:
                continue
            if any(train_groups[c] <= 1 for c in classes[i]):
                continue
            # Skip a large group that would overshoot, unless the class has nothing yet.
            size = sum(c == cls for c, _ in groups[i])
            if val_counts[cls] and val_counts[cls] + size > quota:
                continue
            val.add(i)
            for c, _ in groups[i]:
                val_counts[c] += 1
            for c in classes[i]:
                train_groups[c] -= 1

    train_items = [item for i, g in enumerate(groups) if i not in val for item in g]
    val_items = [item for i, g in enumerate(groups) if i in val for item in g]
    return train_items, val_items
