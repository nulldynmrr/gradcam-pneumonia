"""Utilitas penyimpanan & pemulihan checkpoint pelatihan (resumable untuk Colab GPU)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: int = 0,
    best_val_loss: float = float("inf"),
    best_epoch: int = -1,
    early_stopping_state: Optional[Dict[str, Any]] = None,
    history: Optional[list] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Simpan bobot model, state optimizer, dan metadata progres pelatihan ke disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "epoch": int(epoch),
        "best_val_loss": float(best_val_loss),
        "best_epoch": int(best_epoch),
        "early_stopping_state": early_stopping_state,
        "history": history if history is not None else [],
        "extra": extra if extra is not None else {},
    }
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)
    return path


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    map_location: Any = "cpu",
) -> Dict[str, Any]:
    """Muat checkpoint ke model (dan opsional optimizer), kembalikan payload metadata."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {path}")
    payload = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    if optimizer is not None and payload.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    return payload
