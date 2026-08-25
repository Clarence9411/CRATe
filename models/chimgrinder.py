"""
chimGrinder filter model for CRATe.

Striped Hyena + attention encoder (default six layers, hidden 768, twelve heads)
with parallel gated filters at kernels 3 / 7 / 15 in each Hyena block.
Fine-tuning adds mean pooling and a two-layer MLP classification head.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Union

import torch
import torch.nn as nn

from .rna_mlm_model import create_rna_mlm_model

PAD_OR_N = 4
JUNC_ID = 5  # legacy 'H' junction marker used in training / pipeline
VOCAB_SIZE = 6
FINETUNE_WINDOW = 100

TOKEN_MAP = {
    "A": 0,
    "a": 0,
    "T": 1,
    "t": 1,
    "U": 1,
    "u": 1,
    "C": 2,
    "c": 2,
    "G": 3,
    "g": 3,
    "N": 4,
    "n": 4,
    "H": JUNC_ID,
    "h": JUNC_ID,
}


def default_config_path() -> Path:
    return Path(__file__).with_name("model_config.json")


def load_config(path: Optional[Union[str, Path]] = None) -> dict:
    cfg_path = Path(path) if path else default_config_path()
    with open(cfg_path, encoding="utf-8") as handle:
        return json.load(handle)


class ChimGrinder(nn.Module):
    """Fine-tuned chimGrinder classifier (encoder + 2-class head)."""

    def __init__(
        self,
        vocab_size: int = 6,
        embed_dim: int = 768,
        num_layers: int = 6,
        num_heads: int = 12,
        max_len: int = 101,
        dropout: float = 0.1,
        num_classes: int = 2,
    ):
        super().__init__()
        mlm = create_rna_mlm_model(
            {
                "vocab_size": vocab_size,
                "embed_dim": embed_dim,
                "num_layers": num_layers,
                "num_heads": num_heads,
                "max_len": max_len,
                "dropout": dropout,
            }
        )
        self.encoder = mlm.encoder
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, num_classes),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        hidden = self.encoder(input_ids, attention_mask)
        pooled = hidden.mean(dim=1)
        return self.classifier(pooled)

    @torch.no_grad()
    def predict_proba(self, input_ids: torch.Tensor) -> torch.Tensor:
        self.eval()
        logits = self.forward(input_ids)
        return torch.softmax(logits, dim=-1)[..., 1]


def encode_junction_window(seq_100nt: str, junction_pos: int = 50) -> torch.Tensor:
    """Encode a 100 nt window by inserting junction marker H at junction_pos."""
    if len(seq_100nt) != FINETUNE_WINDOW:
        raise ValueError(f"expected {FINETUNE_WINDOW} nt, got {len(seq_100nt)}")
    marked = seq_100nt[:junction_pos] + "H" + seq_100nt[junction_pos:]
    tokens = [TOKEN_MAP.get(ch, PAD_OR_N) for ch in marked]
    if len(tokens) != 101:
        raise ValueError(f"expected 101 tokens after junction insert, got {len(tokens)}")
    return torch.tensor([tokens], dtype=torch.long)


def count_parameters(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": total,
        "trainable": trainable,
        "total_millions": total / 1e6,
        "trainable_millions": trainable / 1e6,
    }


def load_chimgrinder(
    checkpoint_path: Optional[Union[str, Path]] = None,
    device: str = "cpu",
    num_layers: int = 6,
    download: bool = True,
) -> ChimGrinder:
    """Load fine-tuned chimGrinder weights.

    If ``checkpoint_path`` is omitted or missing, the default fine-tuned
    checkpoint under ``models/`` is used and may be downloaded from GitHub Releases.
    """
    from .download_weights import resolve_weight_path

    path = resolve_weight_path(checkpoint_path, download=download)
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt

    model = ChimGrinder(num_layers=num_layers)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(f"missing keys while loading {path}: {missing[:20]}")
    if unexpected:
        print(f"note: ignored {len(unexpected)} unexpected keys from {path}")
    model.to(device)
    model.eval()
    return model


# Back-compat alias used by older scripts
def load_pretrained_model(checkpoint_path=None, device="cpu", download: bool = True):
    return load_chimgrinder(checkpoint_path, device=device, download=download)
