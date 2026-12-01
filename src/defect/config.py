"""Paths and the class configuration."""
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CLASSES = ROOT / "configs" / "classes.yaml"


@dataclass(frozen=True)
class ClassConfig:
    training: list[str]
    phase2: list[str]
    to_phase2: dict[str, str]


def load_classes(path: Path = DEFAULT_CLASSES) -> ClassConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    cfg = ClassConfig(raw["training_classes"], raw["phase2_classes"], raw["training_to_phase2"])
    if set(cfg.to_phase2) != set(cfg.training):
        raise ValueError(f"{path}: training_to_phase2 must map every training class exactly once")
    unknown = set(cfg.to_phase2.values()) - set(cfg.phase2)
    if unknown:
        raise ValueError(f"{path}: unknown Phase 2 classes {sorted(unknown)}")
    return cfg
