"""Early stopping berbasis validation loss (Bab III Tabel 3.2 & AMBIG-18).

Aturan AMBIG-18:
- `min_delta = 0.0` (pembaruan strict `<`).
- Epoch terbaik adalah iterasi pertama yang mencapai `val_loss` minimum.
- Berhenti apabila `patience` epoch berturut-turut tidak memperbaiki `val_loss`.
"""

from __future__ import annotations

import math
from typing import Any, Dict


class EarlyStopping:
    """Pantau `val_loss` dan hentikan pelatihan bila tidak membaik selama `patience` epoch."""

    def __init__(self, patience: int = 10, min_delta: float = 0.0) -> None:
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best_loss: float = math.inf
        self.best_epoch: int = -1
        self.bad_epochs: int = 0
        self.should_stop: bool = False

    def step(self, val_loss: float, epoch: int) -> bool:
        """Perbarui state untuk satu epoch. Mengembalikan True bila ini epoch terbaik baru."""
        if not math.isfinite(val_loss):
            self.bad_epochs += 1
            if self.bad_epochs >= self.patience:
                self.should_stop = True
            return False

        if val_loss < (self.best_loss - self.min_delta):
            self.best_loss = float(val_loss)
            self.best_epoch = int(epoch)
            self.bad_epochs = 0
            return True

        self.bad_epochs += 1
        if self.bad_epochs >= self.patience:
            self.should_stop = True
        return False

    def state_dict(self) -> Dict[str, Any]:
        return {
            "patience": self.patience,
            "min_delta": self.min_delta,
            "best_loss": self.best_loss,
            "best_epoch": self.best_epoch,
            "bad_epochs": self.bad_epochs,
            "should_stop": self.should_stop,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.patience = int(state["patience"])
        self.min_delta = float(state["min_delta"])
        self.best_loss = float(state["best_loss"])
        self.best_epoch = int(state["best_epoch"])
        self.bad_epochs = int(state["bad_epochs"])
        self.should_stop = bool(state["should_stop"])
