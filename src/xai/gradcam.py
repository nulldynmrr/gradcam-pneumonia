"""Implementasi Grad-CAM murni PyTorch sesuai Kajian Pustaka §2.6.2 & Metodologi §3.3 (G1).

Kontrak matematis terkunci:
- Post-hoc pada `model.eval()` tanpa augmentasi (`D_test`).
- Hook forward & gradien dipasang pada lapisan konvolusi akhir (`conv_head`, 1280x7x7, dapat dikonfigurasi).
- Target kelas = kelas prediksi model:
  * y^c = +z jika p_hat >= 0.5 (prediksi Pneumonia, y_hat = 1)
  * y^c = -z jika p_hat <  0.5 (prediksi Normal, y_hat = 0)
- Bobot kepentingan: alpha_k^c = (1/(u*v)) * sum_{i,j} (d y^c / d A_{i,j}^k)  [Pers. 2.5]
- Peta aktivasi: L = ReLU(sum_k alpha_k^c * A^k)                              [Pers. 2.6]
- Upsample bilinear ke (224, 224) lalu normalisasi min-max ke [0, 1].
- Penanganan kasus tepi (AMBIG-6): jika H_max == 0, kembalikan matriks nol & tandai `is_zero_map=True`.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _resolve_submodule(model: nn.Module, layer_name: str) -> nn.Module:
    """Temukan modul target berdasarkan nama atribut bertitik (misal 'conv_head' atau 'bn2')."""
    curr: nn.Module = model
    for part in layer_name.split("."):
        if not hasattr(curr, part):
            raise AttributeError(
                f"Lapisan target Grad-CAM '{layer_name}' tidak ditemukan pada model (gagal di '{part}')."
            )
        curr = getattr(curr, part)
    return curr


class GradCAM:
    """Ekstraktor peta panas Grad-CAM berbasis hook pada lapisan konvolusi pilihan."""

    def __init__(
        self,
        model: nn.Module,
        target_layer_name: str = "conv_head",
        heatmap_size: Tuple[int, int] = (224, 224),
        decision_threshold: float = 0.5,
    ) -> None:
        self.model = model
        self.target_layer_name = str(target_layer_name)
        self.heatmap_size = (int(heatmap_size[0]), int(heatmap_size[1]))
        self.decision_threshold = float(decision_threshold)

        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None

        self.target_layer = _resolve_submodule(self.model, self.target_layer_name)
        self._fwd_handle = self.target_layer.register_forward_hook(self._on_forward)

    def _on_forward(self, _module: nn.Module, _inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        self._activations = out
        if out.requires_grad:
            out.register_hook(self._on_grad)

    def _on_grad(self, grad: torch.Tensor) -> None:
        self._gradients = grad

    def remove_hooks(self) -> None:
        """Lepas seluruh hook agar tidak menahan memori GPU."""
        if self._fwd_handle is not None:
            self._fwd_handle.remove()
            self._fwd_handle = None
        self._activations = None
        self._gradients = None

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.remove_hooks()

    def generate(
        self,
        x: torch.Tensor,
        target_sign: Optional[torch.Tensor] = None,
    ) -> Dict[str, np.ndarray]:
        """Hitung peta panas Grad-CAM ternormalisasi [0, 1] untuk satu batch masukan `x`.

        Args:
            x: Tensor masukan berukuran `(B, C, H, W)` pada device yang sama dengan model.
            target_sign: Opsional tensor `(B,)` bernilai `+1.0` atau `-1.0`. Jika `None`,
                otomatis mengikuti kelas prediksi model (`+1` jika `sigmoid(z) >= 0.5`, `-1` jika `< 0.5`).

        Returns:
            Dict berisi `heatmaps` `(B, 224, 224)` float32, `logits` `(B,)`, `probs` `(B,)`,
            `preds` `(B,)` int, `target_signs` `(B,)` float32, dan `is_zero_map` `(B,)` bool.
        """
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        self._activations = None
        self._gradients = None

        with torch.enable_grad():
            x_in = x.detach().requires_grad_(True)
            logits = self.model(x_in).squeeze(-1)  # (B,)
            if logits.ndim == 0:
                logits = logits.unsqueeze(0)

            probs = torch.sigmoid(logits)
            preds = (probs >= self.decision_threshold).long()

            if target_sign is None:
                signs = torch.where(preds == 1, torch.ones_like(logits), -torch.ones_like(logits))
            else:
                signs = target_sign.to(logits.device, dtype=logits.dtype).view(-1)

            # Karena batch di mode eval() (BN statis), turunan penjumlahan skor antar-sampel independen
            target_scores = signs * logits
            target_scores.sum().backward()

            if self._activations is None or self._gradients is None:
                raise RuntimeError(
                    f"Hook Grad-CAM pada '{self.target_layer_name}' gagal menangkap aktivasi/gradien!"
                )

            acts = self._activations.detach()   # (B, K, u, v)
            grads = self._gradients.detach()    # (B, K, u, v)

            # Pers. (2.5): Global average pooling gradien pada dimensi spasial (u, v)
            weights = grads.mean(dim=(2, 3), keepdim=True)          # (B, K, 1, 1)
            # Pers. (2.6): Kombinasi linear berbobot + ReLU
            cam = F.relu((weights * acts).sum(dim=1, keepdim=True))  # (B, 1, u, v)

            # Upsample bilinear ke 224x224
            cam_up = F.interpolate(
                cam,
                size=self.heatmap_size,
                mode="bilinear",
                align_corners=False,
            ).squeeze(1)  # (B, 224, 224)

            cam_np = cam_up.cpu().numpy().astype(np.float32)

        # Normalisasi min-max per citra ke [0, 1] dengan penanganan zero-map aman (AMBIG-6)
        b_size = cam_np.shape[0]
        heatmaps = np.zeros_like(cam_np, dtype=np.float32)
        is_zero_map = np.zeros((b_size,), dtype=bool)

        for i in range(b_size):
            h_i = cam_np[i]
            h_max = float(h_i.max())
            h_min = float(h_i.min())
            if h_max <= 0.0:
                is_zero_map[i] = True
                heatmaps[i] = 0.0
            elif h_max > h_min:
                heatmaps[i] = (h_i - h_min) / (h_max - h_min)
            else:
                # Aktivasi positif konstan merata -> skala 1.0 (menghindari 0/0)
                heatmaps[i] = 1.0

        self.model.zero_grad(set_to_none=True)
        self._activations = None
        self._gradients = None

        return {
            "heatmaps": heatmaps,
            "logits": logits.detach().cpu().numpy().astype(np.float32),
            "probs": probs.detach().cpu().numpy().astype(np.float32),
            "preds": preds.detach().cpu().numpy().astype(int),
            "target_signs": signs.detach().cpu().numpy().astype(np.float32),
            "is_zero_map": is_zero_map,
        }
