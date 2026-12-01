"""Predict classes for an image or a folder of images and write a CSV.

    python phase2_evaluation/predict.py --model models/run/model.onnx --input path/to/images
"""
import argparse
import csv
from pathlib import Path

from defect.config import DEFAULT_CLASSES, ROOT, load_classes
from defect.data import list_images
from defect.inference import OnnxClassifier, to_phase2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True, help="image file or folder")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "predictions.csv")
    parser.add_argument("--classes", type=Path, default=DEFAULT_CLASSES)
    parser.add_argument("--model-classes", type=Path, help="JSON list, for models without class metadata")
    parser.add_argument("--img-size", type=int, help="for models without size metadata")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    paths = [args.input] if args.input.is_file() else list_images(args.input)
    if not paths:
        raise SystemExit(f"No images found at {args.input}")
    cfg = load_classes(args.classes)
    model = OnnxClassifier(args.model, args.model_classes, args.img_size)
    probabilities = model.predict(paths, args.batch_size)
    phase2 = to_phase2(probabilities, model.classes, cfg)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "model_class", "model_confidence", "phase2_class", "phase2_confidence"])
        for path, row, mapped in zip(paths, probabilities, phase2):
            name = path.name if args.input.is_file() else path.relative_to(args.input).as_posix()
            writer.writerow([name, model.classes[row.argmax()], f"{row.max():.6f}",
                             cfg.phase2[mapped.argmax()], f"{mapped.max():.6f}"])
    print(f"{len(paths)} predictions written to {args.output}")


if __name__ == "__main__":
    main()
