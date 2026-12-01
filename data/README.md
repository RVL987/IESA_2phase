# Data

Images are not tracked by git.

Dataset link: <https://drive.google.com/file/d/1qOoRbfl7UOKl3At-ZgJiwWrNlG-Rgs-c/view?usp=sharing>

`Balanced_Dataset.zip` (about 2.4 GB) holds augmented training and validation folders. Its
non-augmented images are the same 129 files counted below, so it adds no new source images. Its
augmented copies were made by the old script with the noise bug; use `prepare_dataset.py` on the
originals instead.

## Layout

One folder per class under `data/raw/`. The folder name is the class label.

| Folder             | Images in the working copy |
|--------------------|---------------------------:|
| `bridge`           | 15 |
| `Clean`            | 26 |
| `Crack`            |  3 |
| `malformed_via`    |  5 |
| `Open_circuit`     |  5 |
| `Other`            | 34 |
| `Scratch_CMP`      |  7 |
| `viapinholedefect` | 17 |
| `viavoiddefect`    | 17 |
| **Total**          | **129** |

## Known limitations

- Each of `viapinholedefect` and `viavoiddefect` is a set of variations of one base picture, so
  validation scores for them are optimistic.
- Several classes are very small (`Crack` has 3 images). Metrics for them will not be meaningful.
- Some screenshot filenames (timestamps) appear in more than one class folder. They may be crops of
  the same source image, so keep the original filenames and watch for train/validation leakage.
- **LER:** the earlier Phase 2 results listed an `LER` class. Its origin is unknown and there is no
  LER training data here, so a model trained on these folders cannot predict it.
