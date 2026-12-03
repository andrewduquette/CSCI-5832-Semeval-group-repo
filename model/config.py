"""Model B size presets (~20 tokens/param family on ~11.5M corpus tokens)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any


@dataclass
class ModelConfig:
    vocab_size: int = 4096
    d_model: int = 128
    n_layers: int = 2
    n_heads: int = 4
    ffn_mult: int = 4
    max_len: int = 160
    dropout: float = 0.2

    @property
    def d_ff(self) -> int:
        return self.d_model * self.ffn_mult

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModelConfig":
        allowed = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in allowed})

    @classmethod
    def preset(cls, name: str) -> "ModelConfig":
        """
        Rough fits for tokens // 20 with up to 4 epochs (~2.3M params):
          tiny/small/base OK; medium is over that budget.
        """
        presets = {
            "tiny": cls(vocab_size=2048, d_model=64, n_layers=2, n_heads=4, dropout=0.3, max_len=128),
            "small": cls(vocab_size=4096, d_model=128, n_layers=2, n_heads=4, dropout=0.2, max_len=160),
            "base": cls(vocab_size=4096, d_model=128, n_layers=4, n_heads=4, dropout=0.2, max_len=160),
            "medium": cls(vocab_size=8192, d_model=192, n_layers=4, n_heads=6, dropout=0.15, max_len=192),
        }
        if name not in presets:
            raise KeyError(f"Unknown preset {name!r}. Choose from {sorted(presets)}")
        return presets[name]
