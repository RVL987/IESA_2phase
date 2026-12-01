# DeepDefect-AI

Semiconductor wafer and die defect classification with MobileNetV3-Small, exported to ONNX.

- **Phase 1, training:** prepare a balanced dataset, train a classifier and export it to ONNX.
- **Phase 2, evaluation:** run the exported model on a labelled test set and report metrics.

## Results

**Validation results, not test results.** 39 held-out images, which were also used to choose the best
epoch. No separate test set is available, so expect lower accuracy on new data.

| Classes | Correct | Accuracy | Macro recall | Macro F1 |
|---------|--------:|---------:|-------------:|---------:|
| 9 training classes | 32 / 39 | 82.1% | 0.767 | 0.766 |
| 8 Phase 2 names (provisional mapping, no LER samples) | 32 / 39 | 82.1% | 0.760 | 0.741 |

Macro scores average over classes that have samples. The "macro avg" row in the 8-class report also
counts the empty `LER` class, so it is lower (F1 0.648).

How to read these numbers:

- **Small sample.** The 95% interval for 32/39 is about 67% to 91%. Most classes have 1 to 5 images.
- **The via scores are optimistic.** All 10 `viapinholedefect` and `viavoiddefect` images were
  correct, but each of those classes consists of variations of one base picture that appear in both
  training and validation. On the other 29 images, 22 were correct (75.9%).
- **`Open_circuit` failed.** Both validation images were predicted as `Clean`.

Full reports: [9 classes](docs/results/val_9class/classification_report.txt),
[8 classes](docs/results/val_8class/classification_report.txt),
[training history](docs/results/training_history.json).

![Confusion matrix, 9 classes](docs/results/val_9class/confusion_matrix.png)

### How they were produced

- Code at commit `6516717`, CPU, PyTorch 2.15.0, seed 42, default settings plus `--workers 2`.
- Training was set to 20 epochs but stopped for low memory after epoch 14. The evaluated model is the
  best one, from **epoch 3**. Keep `--epochs 20` when repeating it, because the learning-rate
  schedule depends on that value.
- Evaluation: `evaluate.py --data data/processed/val`, with `--label-space training` or `phase2`.
- This is a single run. Repeat training has not been checked for identical numbers, and the model
  file is not stored in the repository.

## Layout

```
.
├── configs/classes.yaml        # class names, model output order, Phase 2 mapping
├── src/defect/                 # shared code
├── phase1_training/
│   ├── prepare_dataset.py      # split and augment
│   ├── train.py
│   └── export_onnx.py
├── phase2_evaluation/
│   ├── predict.py              # unlabelled images -> CSV
│   └── evaluate.py             # labelled images -> report and confusion matrix
├── tests/
├── data/                       # images (local only), see data/README.md
├── models/                     # model files (local only), see models/README.md
└── results/                    # generated, not tracked
```

## Setup

Python 3.11 or newer. Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

On Linux or macOS, activate with `source .venv/bin/activate`.

## Usage

Run from the repository root.

```bash
# 1. Split data/raw into data/processed (70/30) and augment the training set to 1500 per class
python phase1_training/prepare_dataset.py

# 2. Train. Saves models/run/best_model.pth (best validation macro F1)
python phase1_training/train.py --epochs 20

# 3. Export to models/run/model.onnx and check it against PyTorch
python phase1_training/export_onnx.py

# 4. Evaluate on a labelled folder: <test_set>/<class>/<images>
python phase2_evaluation/evaluate.py --model models/run/model.onnx --data path/to/test_set

# Or predict unlabelled images
python phase2_evaluation/predict.py --model models/run/model.onnx --input path/to/images
```

Every script lists its options with `--help`. Existing datasets and checkpoints are only replaced
with `--overwrite`. The first training run downloads ImageNet weights (`--no-pretrained` skips this).

`evaluate.py` writes `classification_report.txt`, `metrics.json`, `predictions.csv` and
`confusion_matrix.png` to `results/evaluation/`. `metrics.json` records the model's hash and the
git commit.

## Classes

The model predicts the 9 training classes. For Phase 2 they are merged into 8 names, adding the
probabilities of merged classes:

| Training class | Phase 2 class |
|----------------|---------------|
| `bridge` | Bridge |
| `Scratch_CMP` | CMP |
| `Clean` | Clean |
| `Crack` | Cracks |
| `Open_circuit` | Opens |
| `Other` | Other |
| `malformed_via`, `viapinholedefect`, `viavoiddefect` | Vias |
| *(none)* | LER |

- **This mapping is inferred from the names.** The original was not recorded, so check it against the
  Phase 2 rules in `configs/classes.yaml`.
- **LER cannot be predicted.** There is no training data for it. Evaluation counts every LER sample
  as an error and says so in the report.

## Limitations

- The images in `data/raw` are very few (129, with 3 in `Crack`). Augmented copies add no new
  information, and validation scores on a handful of images are not meaningful.
- The validation set is used to pick the best epoch, so report final results on a separate test set.
- Related images (identical files, or the same screenshot filename) are kept on one side of the
  split. Crops of one source under different names are not detected.
- Training is seeded, but results can still differ slightly between machines and library versions.
- INT8 quantization is not implemented.

## Tests

```bash
python -m unittest discover tests
```

## Contributors

- **Deep Learning Engineer:** Jaiwant D
- **Data Pipeline:** Vishvesh B
- **Dataset Extraction:** Venkadalakshmi R
- **VLSI Enthusiast:** Shandini M

## License

MIT, see [LICENSE](LICENSE).
