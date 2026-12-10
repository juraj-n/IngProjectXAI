# src/data/shortcuts.py
import json
import zlib
from dataclasses import dataclass, asdict
from pathlib import Path

import torch


@dataclass(frozen=True)
class ShortcutConfig:
    type: str = "square"
    size: int = 16
    position: str = "top_left"    # top_left, top_right, bottom_left, bottom_right
    strength: float = 1.0         # grey level in [0, 1]; 1.0 = pure white
    fraction: float = 1.0         # share of target-class images that get the shortcut
    target_label: int = 1         # class that receives the shortcut (1 = ALL)
    seed: int = 81                # makes the choice of images reproducible

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text()))


class ShortcutInjector:
    def __init__(self, config: ShortcutConfig):
        if config.type != "square":
            raise ValueError(f"Unknown shortcut type: {config.type}")
        self.cfg = config

    def _selected(self, sample_id) -> bool:
        if self.cfg.fraction >= 1.0:
            return True
        if sample_id is None:
            raise ValueError("sample_id is required when fraction < 1.0")
        h = zlib.crc32(f"{self.cfg.seed}-{sample_id}".encode()) % 10_000
        return h < self.cfg.fraction * 10_000

    def _corner(self, h, w):
        s = self.cfg.size
        pos = self.cfg.position
        top = 0 if "top" in pos else h - s
        left = 0 if "left" in pos else w - s
        return top, left

    def __call__(self, img: torch.Tensor, label: int, sample_id=None) -> torch.Tensor:
        if label != self.cfg.target_label or not self._selected(sample_id):
            return img
        img = img.clone()
        _, h, w = img.shape
        top, left = self._corner(h, w)
        s = self.cfg.size
        img[:, top:top + s, left:left + s] = self.cfg.strength
        return img