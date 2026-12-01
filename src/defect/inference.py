"""ONNX Runtime inference."""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .config import ClassConfig
from .data import preprocess, read_image


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
    return shifted / shifted.sum(axis=1, keepdims=True)


class OnnxClassifier:
    """Wraps an ONNX model with its class names and input size.

    Both are read from the metadata written by export_onnx.py. For other models they
    must be passed in, because a wrong class order gives silently wrong results.
    """

    def __init__(self, model_path: Path, classes_json: Path | None = None, img_size: int | None = None):
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        metadata = self.session.get_modelmeta().custom_metadata_map
        if classes_json:
            self.classes = json.loads(Path(classes_json).read_text(encoding="utf-8"))
        elif "classes" in metadata:
            self.classes = json.loads(metadata["classes"])
        else:
            raise ValueError(f"{model_path} has no class names. Pass --model-classes with a JSON list "
                             "in the model's output order.")
        self.img_size = img_size or int(metadata.get("img_size", 0))
        if not self.img_size:
            raise ValueError(f"{model_path} has no input size. Pass --img-size.")
        self.input = self.session.get_inputs()[0]
        outputs = self.session.get_outputs()[0].shape[-1]
        if isinstance(outputs, int) and outputs != len(self.classes):
            raise ValueError(f"Model has {outputs} outputs but {len(self.classes)} class names were given")

    def predict(self, paths: list[Path], batch_size: int = 32) -> np.ndarray:
        """Class probabilities, shape (len(paths), len(classes))."""
        fixed = self.input.shape[0]
        if isinstance(fixed, int):
            if fixed != 1:
                raise ValueError(f"Models with a fixed batch size of {fixed} are not supported")
            batch_size = 1
        results = []
        for start in range(0, len(paths), batch_size):
            chunk = paths[start:start + batch_size]
            batch = np.stack([preprocess(read_image(p), self.img_size) for p in chunk])
            results.append(softmax(self.session.run(None, {self.input.name: batch})[0]))
        return np.concatenate(results)


def to_phase2(probabilities: np.ndarray, model_classes: list[str], cfg: ClassConfig) -> np.ndarray:
    """Convert model probabilities to Phase 2 classes, summing classes that merge.

    Names that are training classes are mapped; Phase 2 names are only reordered.
    """
    output = np.zeros((len(probabilities), len(cfg.phase2)), dtype=probabilities.dtype)
    for i, name in enumerate(model_classes):
        target = cfg.to_phase2.get(name, name if name in cfg.phase2 else None)
        if target is None:
            raise ValueError(f"Model class {name!r} is not in the class configuration")
        output[:, cfg.phase2.index(target)] += probabilities[:, i]
    return output
