# Models

Model files are not tracked by git.

| File                   | Size   | Contents |
|------------------------|--------|----------|
| `Quantized_model.onnx` | ~10 MB | **Not a defect classifier.** |
| `Trained_model.data`   | ~40 MB | Raw float weights whose size matches the same placeholder model. |

`Quantized_model.onnx` is a single quantized linear layer with 1000 inputs and 10000 outputs,
exported from a class named `DummyModel`. It does not take images. The values in
`Trained_model.data` span exactly the range of PyTorch's default random initialisation for such a
layer, which indicates it was never trained. Do not use or cite either file as a project result.

New models are written to `models/run/` by `phase1_training/train.py` and `export_onnx.py`. Those
ONNX files carry their class names and input size. The results in the main README come from a
model in that folder.
