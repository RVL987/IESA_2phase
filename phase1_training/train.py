"""Train the classifier on the prepared dataset.

    python phase1_training/train.py --epochs 20
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from defect.config import DEFAULT_CLASSES, ROOT, load_classes
from defect.data import list_images, preprocess, read_image
from defect.metrics import compute_metrics
from defect.model import build_model
from defect.utils import git_commit, sha256_file


class ImageFolder(Dataset):
    """folder/<class>/<image>, with labels in the configured class order."""

    def __init__(self, folder: Path, classes: list[str], img_size: int, require_all: bool):
        self.img_size = img_size
        self.items = []
        for label, cls in enumerate(classes):
            images = list_images(folder / cls)
            if require_all and not images:
                raise SystemExit(f"No images in {folder / cls}. Run prepare_dataset.py first.")
            self.items += [(path, label) for path in images]
        if not self.items:
            raise SystemExit(f"No images in {folder}. Run prepare_dataset.py first.")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        path, label = self.items[index]
        return torch.from_numpy(preprocess(read_image(path), self.img_size).copy()), label


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--output", type=Path, default=ROOT / "models" / "run")
    parser.add_argument("--classes", type=Path, default=DEFAULT_CLASSES)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=3e-4, help="peak learning rate for OneCycleLR")
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true", help="skip the ImageNet weights")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    checkpoint_path = args.output / "best_model.pth"
    if checkpoint_path.exists() and not args.overwrite:
        raise SystemExit(f"{checkpoint_path} exists. Choose another --output or use --overwrite.")

    seed_everything(args.seed)
    classes = load_classes(args.classes).training
    train_set = ImageFolder(args.data / "train", classes, args.img_size, require_all=True)
    val_set = ImageFolder(args.data / "val", classes, args.img_size, require_all=False)
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        # A final batch of one image breaks batch normalisation.
        drop_last=len(train_set) % args.batch_size == 1,
        generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(val_set, batch_size=args.batch_size, num_workers=args.workers)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    model = build_model(len(classes), pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=len(train_loader))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    print(f"Device: {device} | train {len(train_set)} | val {len(val_set)}")

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "classes.json").write_text(json.dumps(classes, indent=2), encoding="utf-8")
    manifest = args.data / "manifest.json"
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    run = {"settings": settings, "git_commit": git_commit(), "torch": str(torch.__version__),
           "dataset_manifest_sha256": sha256_file(manifest) if manifest.is_file() else None}

    best, history = -1.0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for images, labels in tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}"):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=use_amp):
                loss = criterion(model(images), labels)
            scaler.scale(loss).backward()
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale:  # the optimizer step was not skipped
                scheduler.step()
            total += loss.item() * len(labels)
            seen += len(labels)

        model.eval()
        true, predicted = [], []
        with torch.inference_mode():
            for images, labels in val_loader:
                predicted += [classes[i] for i in model(images.to(device)).argmax(1).tolist()]
                true += [classes[i] for i in labels.tolist()]
        metrics = compute_metrics(true, predicted, classes)
        row = {"epoch": epoch, "train_loss": total / seen, "val_accuracy": metrics["accuracy"],
               "val_macro_f1": metrics["macro_f1"]}
        history.append(row)
        print(f"loss {row['train_loss']:.4f} | val accuracy {row['val_accuracy']:.4f} "
              f"| val macro F1 {row['val_macro_f1']:.4f}")
        # Macro F1 so that large classes do not dominate model selection.
        if metrics["macro_f1"] > best:
            best = metrics["macro_f1"]
            torch.save({"state_dict": model.state_dict(), "classes": classes, "img_size": args.img_size,
                        "epoch": epoch, "val_macro_f1": best, "run": run}, checkpoint_path)
        (args.output / "history.json").write_text(
            json.dumps({**run, "epochs": history}, indent=2), encoding="utf-8")

    print(f"Best val macro F1 {best:.4f}. Checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
