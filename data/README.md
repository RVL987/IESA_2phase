# Data

Images are not tracked by git.

Dataset link: <https://drive.google.com/file/d/1qOoRbfl7UOKl3At-ZgJiwWrNlG-Rgs-c/view?usp=sharing>

The link comes from the original project README. Its contents have not been compared with the
counts below.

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

- Several classes are very small (`Crack` has 3 images). Metrics for them will not be meaningful.
- Some screenshot filenames (timestamps) appear in more than one class folder. They may be crops of
  the same source image, so keep the original filenames and watch for train/validation leakage.
- **LER:** the earlier Phase 2 results listed an `LER` class. Its origin is unknown and there is no
  LER training data here, so a model trained on these folders cannot predict it.
