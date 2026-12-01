import tempfile
import unittest
from pathlib import Path

import numpy as np

from defect.augment import add_gaussian_noise
from defect.config import load_classes
from defect.data import group_images, split_groups
from defect.inference import to_phase2


class NoiseTest(unittest.TestCase):
    def test_noise_is_zero_mean_without_wraparound(self):
        image = np.full((200, 200, 3), 20, dtype=np.uint8)
        noisy = add_gaussian_noise(image, np.random.default_rng(0), sigma=5)
        self.assertAlmostEqual(float(noisy.mean()), 20, delta=0.2)
        self.assertLess(int(noisy.max()), 60)


class SplitTest(unittest.TestCase):
    SHARED = "Screenshot 2026-02-08 015404.png"

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def make(self, cls, name, content=None):
        path = self.root / cls / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes((content or f"{cls}/{name}").encode())
        return cls, path

    def items(self):
        items = [self.make(c, self.SHARED) for c in ("a", "b")]
        items += [self.make(c, f"{i}.png") for c in ("a", "b") for i in range(8)]
        items += [self.make("c", "x.png", "same"), self.make("c", "y.png", "same")]
        items += [self.make("c", f"{i}.png") for i in range(2)]
        return items

    def test_related_images_stay_together_and_every_class_is_in_both_sides(self):
        items = self.items()
        for seed in range(30):
            train, val = split_groups(group_images(items), 0.3, seed)
            self.assertEqual(sorted(train + val), sorted(items))
            for names in ({self.SHARED}, {"x.png", "y.png"}):
                self.assertEqual(len({item in train for item in items if item[1].name in names}), 1)
            for cls in "abc":
                self.assertIn(cls, {c for c, _ in train})
                self.assertIn(cls, {c for c, _ in val})

    def test_numbered_names_are_not_linked_across_classes(self):
        items = [self.make("a", "1.png"), self.make("b", "1.png")]
        self.assertEqual(len(group_images(items)), 2)

    def test_split_is_seeded(self):
        groups = group_images(self.items())
        self.assertEqual(split_groups(groups, 0.3, 7), split_groups(groups, 0.3, 7))


class MappingTest(unittest.TestCase):
    def test_via_classes_are_summed_and_ler_is_empty(self):
        cfg = load_classes()
        probabilities = np.full((1, len(cfg.training)), 1 / len(cfg.training))
        mapped = to_phase2(probabilities, cfg.training, cfg)[0]
        self.assertAlmostEqual(mapped[cfg.phase2.index("Vias")], 3 / 9)
        self.assertEqual(mapped[cfg.phase2.index("LER")], 0)
        self.assertAlmostEqual(mapped.sum(), 1)

    def test_unknown_model_class_is_rejected(self):
        with self.assertRaises(ValueError):
            to_phase2(np.ones((1, 1)), ["nonsense"], load_classes())


if __name__ == "__main__":
    unittest.main()
