"""Evaluate an ONNX model on a labelled folder: <data>/<class>/<images>.

    python phase2_evaluation/evaluate.py --model models/run/model.onnx --data path/to/test_set

Every output file comes from the same set of predictions.
"""
import argparse
import csv
import json
from pathlib import Path

from defect.config import DEFAULT_CLASSES, ROOT, load_classes
from defect.data import list_images
from defect.inference import OnnxClassifier, to_phase2
from defect.metrics import compute_metrics, format_report, plot_confusion_matrix
from defect.utils import git_commit, sha256_file


def label_for(folder: str, label_space: str, cfg) -> str | None:
    """Match a folder name to a class, ignoring case."""
    if label_space == "training":
        return {c.lower(): c for c in cfg.training}.get(folder.lower())
    names = {c.lower(): c for c in cfg.phase2}
    names.update({c.lower(): cfg.to_phase2[c] for c in cfg.training})
    return names.get(folder.lower())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "evaluation")
    parser.add_argument("--label-space", choices=["phase2", "training"], default="phase2")
    parser.add_argument("--classes", type=Path, default=DEFAULT_CLASSES)
    parser.add_argument("--model-classes", type=Path, help="JSON list, for models without class metadata")
    parser.add_argument("--img-size", type=int, help="for models without size metadata")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    cfg = load_classes(args.classes)
    if not args.data.is_dir():
        raise SystemExit(f"{args.data} is not a folder")
    loose = [p for p in list_images(args.data) if p.parent == args.data]
    if loose:
        raise SystemExit(f"{len(loose)} images are not inside a class folder, for example {loose[0].name}")
    paths, true = [], []
    for folder in sorted(p for p in args.data.iterdir() if p.is_dir()):
        images = list_images(folder)
        label = label_for(folder.name, args.label_space, cfg)
        if images and label is None:
            raise SystemExit(f"Unknown class folder {folder.name!r}. Rename it or update {args.classes}.")
        paths += images
        true += [label] * len(images)
    if not paths:
        raise SystemExit(f"No labelled images in {args.data}")

    model = OnnxClassifier(args.model, args.model_classes, args.img_size)
    probabilities = model.predict(paths, args.batch_size)
    if args.label_space == "phase2":
        classes, probabilities = cfg.phase2, to_phase2(probabilities, model.classes, cfg)
        reachable = {cfg.to_phase2.get(c, c) for c in model.classes}
    else:
        classes, reachable = cfg.training, set(model.classes)
        if sorted(model.classes) != sorted(classes):
            raise SystemExit("This model's classes do not match the training classes")
        probabilities = probabilities[:, [model.classes.index(c) for c in classes]]
    predicted = [classes[i] for i in probabilities.argmax(axis=1)]

    metrics = compute_metrics(true, predicted, classes)
    notes = []
    for cls in classes:
        count = true.count(cls)
        if cls not in reachable:
            notes.append(f"The model cannot predict {cls}. Samples of it in this set: {count}, "
                         "all counted as errors.")
        elif count == 0:
            notes.append(f"{cls} has no samples.")
        elif count < 10:
            notes.append(f"{cls} has too few samples ({count}) for reliable scores.")

    metrics["run"] = {"model": args.model.name, "model_sha256": sha256_file(args.model),
                      "data": args.data.name, "label_space": args.label_space,
                      "git_commit": git_commit(), "notes": notes}
    args.output.mkdir(parents=True, exist_ok=True)
    report = format_report(true, predicted, metrics, notes)
    (args.output / "classification_report.txt").write_text(report, encoding="utf-8")
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with open(args.output / "predictions.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "true_class", "predicted_class", "confidence"])
        for path, label, guess, row in zip(paths, true, predicted, probabilities):
            writer.writerow([path.relative_to(args.data).as_posix(), label, guess, f"{row.max():.6f}"])
    plot_confusion_matrix(metrics, args.output / "confusion_matrix.png")
    print(report)
    print(f"Results written to {args.output}")


if __name__ == "__main__":
    main()
