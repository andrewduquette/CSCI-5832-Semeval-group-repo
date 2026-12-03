"""
Small cross-encoder from scratch (no pretrained weights).

Input layout (build outside this module):
  [CLS] <year_bin> sentence with <t> target </t> [SEP] target : definition [SEP]

Head (plan §4.3):
  concat(h_cls, h_tgt, h_tgt * h_def, |h_tgt - h_def|) -> MLP -> logit
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .config import ModelConfig


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None):
        h, _ = self.attn(x, x, x, key_padding_mask=key_padding_mask, need_weights=False)
        x = self.norm1(x + self.dropout(h))
        x = self.norm2(x + self.ff(x))
        return x


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """x: (B, T, D), mask: (B, T) with 1 = keep."""
    mask = mask.unsqueeze(-1).float()
    denom = mask.sum(dim=1).clamp(min=1.0)
    return (x * mask).sum(dim=1) / denom


class CrossEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError(
                f"d_model ({cfg.d_model}) must be divisible by n_heads ({cfg.n_heads})"
            )
        self.cfg = cfg
        self.tok_embed = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=0)
        self.pos_embed = nn.Embedding(cfg.max_len, cfg.d_model)
        self.seg_embed = nn.Embedding(2, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout)
                for _ in range(cfg.n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Sequential(
            nn.Linear(cfg.d_model * 4, cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, 1),
        )
        self._reset_parameters()

    def _reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.padding_idx is not None:
                    with torch.no_grad():
                        module.weight[module.padding_idx].zero_()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
        target_mask: torch.Tensor,
        def_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return logits of shape (batch,)."""
        bsz, seqlen = input_ids.shape
        positions = torch.arange(seqlen, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
        x = (
            self.tok_embed(input_ids)
            + self.pos_embed(positions)
            + self.seg_embed(token_type_ids)
        )
        x = self.dropout(x)

        key_padding_mask = attention_mask == 0
        for block in self.blocks:
            x = block(x, key_padding_mask)
        x = self.final_norm(x)

        h_cls = x[:, 0]
        h_tgt = masked_mean(x, target_mask)
        h_def = masked_mean(x, def_mask)
        h_tgt = torch.where(target_mask.sum(-1, keepdim=True) > 0, h_tgt, h_cls)
        h_def = torch.where(def_mask.sum(-1, keepdim=True) > 0, h_def, h_cls)

        feats = torch.cat(
            [h_cls, h_tgt, h_tgt * h_def, torch.abs(h_tgt - h_def)], dim=-1
        )
        return self.head(feats).squeeze(-1)


def build_model(cfg: ModelConfig | None = None, preset: str = "small") -> CrossEncoder:
    if cfg is None:
        cfg = ModelConfig.preset(preset)
    return CrossEncoder(cfg)


def count_parameters(model: nn.Module) -> dict[str, int]:
    total = emb = 0
    for name, p in model.named_parameters():
        n = p.numel()
        total += n
        if "embed" in name.lower():
            emb += n
    return {"total": total, "embedding": emb, "non_embedding": total - emb}


if __name__ == "__main__":
    for name in ("tiny", "small", "base", "medium"):
        m = build_model(preset=name)
        print(name, count_parameters(m))
