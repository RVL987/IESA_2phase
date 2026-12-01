"""Export a checkpoint to a single self-contained ONNX file and check it.

    python phase1_training/export_onnx.py --checkpoint models/run/best_model.pth
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from defect.config import ROOT
from defect.model import build_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "models" / "run" / "best_model.pth")
    parser.add_argument("--output", type=Path, help="default: model.onnx next to the checkpoint")
    parser.add_argument("--opset", type=int, default=18)
    args = parser.parse_args()
    output = args.output or args.checkpoint.with_name("model.onnx")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    classes, img_size = checkpoint["classes"], checkpoint["img_size"]
    model = build_model(len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    output.parent.mkdir(parents=True, exist_ok=True)
    example = torch.zeros(2, 3, img_size, img_size)
    torch.onnx.export(
        model, (example,), str(output), input_names=["input"], output_names=["logits"],
        opset_version=args.opset, dynamo=True, external_data=False,
        verbose=False,  # progress output contains characters the Windows console cannot print
        dynamic_shapes=({0: torch.export.Dim("batch")},))

    exported = onnx.load(str(output))
    onnx.helper.set_model_props(exported, {"classes": json.dumps(classes), "img_size": str(img_size)})
    onnx.checker.check_model(exported)
    onnx.save(exported, str(output))

    # Compare outputs, using a batch size different from the export example.
    sample = torch.randn(3, 3, img_size, img_size, generator=torch.Generator().manual_seed(0))
    with torch.inference_mode():
        expected = model(sample).numpy()
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    actual = session.run(None, {"input": sample.numpy()})[0]
    difference = float(np.abs(expected - actual).max())
    if difference > 1e-3:
        raise SystemExit(f"ONNX output differs from PyTorch (max difference {difference:.2e})")
    print(f"Exported {output} (max difference from PyTorch {difference:.2e})")


if __name__ == "__main__":
    main()
