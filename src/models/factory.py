"""Factory pembuat model EfficientNet-B0 untuk ketiga skema konfigurasi masukan.

Mengacu pada Proposal Bab III §3.3 & §3.4 (M1, M2):
- Backbone: `efficientnet_b0` dari `timm`, bobot pralatih ImageNet, full fine-tuning.
- Classifier head: GAP -> Dropout(p=0.2) -> Linear(1280, 1) menghasilkan 1 logit z.
- Konfigurasi `baseline_3ch` & `hardmask_3ch`: stem 3-channel standar `(32, 3, 3, 3)`.
- Konfigurasi `fusion_4ch`: stem 4-channel `(32, 4, 3, 3)` hasil adaptasi manual Persamaan (3.2).
"""

from __future__ import annotations

from typing import Dict, Any

import timm
import torch.nn as nn

from src.models.fusion4ch import adapt_stem_to_4ch

VALID_SCHEMES = ("baseline_3ch", "hardmask_3ch", "fusion_4ch")


def create_model(
    scheme: str,
    pretrained: bool = True,
    dropout: float = 0.2,
    num_classes: int = 1,
    architecture: str = "efficientnet_b0",
) -> nn.Module:
    """Bangun EfficientNet-B0 sesuai konfigurasi masukan dan kontrak Bab III."""
    scheme_norm = scheme.strip().lower()
    if scheme_norm not in VALID_SCHEMES:
        raise ValueError(f"Skema model '{scheme}' tidak dikenal. Pilih salah satu dari {VALID_SCHEMES}.")

    # WAJIB in_chans=3 saat memuat dari timm agar adaptasi 4-ch selalu memakai Pers. (3.2)
    model = timm.create_model(
        architecture,
        pretrained=bool(pretrained),
        num_classes=int(num_classes),
        in_chans=3,
        drop_rate=float(dropout),
    )

    if scheme_norm == "fusion_4ch":
        model = adapt_stem_to_4ch(model)

    # Full fine-tuning (Bab III §3.4): seluruh parameter dapat dilatih
    for p in model.parameters():
        p.requires_grad = True

    model.input_scheme = scheme_norm  # type: ignore[attr-defined]
    model.in_chans = 4 if scheme_norm == "fusion_4ch" else 3  # type: ignore[attr-defined]
    return model


def create_model_from_config(scheme: str, cfg: Dict[str, Any], pretrained: bool = True) -> nn.Module:
    """Bangun EfficientNet-B0 langsung dari `configs/config.yaml`."""
    m_cfg = cfg["locked"]["model"]
    return create_model(
        scheme=scheme,
        pretrained=pretrained,
        dropout=float(m_cfg["dropout"]["value"]),
        num_classes=int(m_cfg["n_logits"]["value"]),
        architecture=str(m_cfg["architecture"]["value"]),
    )
