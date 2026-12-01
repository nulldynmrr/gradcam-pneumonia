"""Metrik kuantitatif lokalisasi Grad-CAM terhadap lung mask biner (ACR, ACR_norm, IoU-Paru).

Mengacu pada Kajian Pustaka §2.6.2 (Pers. 2.4, 2.5, 2.6 / 2.7, 2.8) & AMBIG-6, AMBIG-7, AMBIG-14:
- ACR = sum(H_CAM * M) / (sum(H_CAM) + eps), eps = 1e-6.
- r_paru = (1 / (H * W)) * sum(M) pada M_224.
- ACR_norm = ACR / r_paru.
- IoU-Paru = |B_tau & M| / |B_tau | M|, dengan B_tau = (H_CAM >= quantile(0.70)) & (H_CAM > 0) (top-30%).
"""

from __future__ import annotations

from typing import Dict

import numpy as np


def compute_acr(
    heatmap: np.ndarray,
    lung_mask: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Hitung Activation Containment Ratio (ACR) dalam rentang [0, 1]."""
    h = np.asarray(heatmap, dtype=np.float64)
    m = (np.asarray(lung_mask) > 0).astype(np.float64)
    assert h.shape == m.shape, f"Dimensi heatmap {h.shape} != lung_mask {m.shape}!"
    e_in = float(np.sum(h * m))
    e_total = float(np.sum(h))
    return float(e_in / (e_total + float(eps)))


def compute_acr_norm(acr: float, r_paru: float, eps: float = 1e-6) -> float:
    """Hitung ACR ternormalisasi luas paru: ACR_norm = ACR / r_paru."""
    if r_paru <= 0.0:
        return 0.0
    return float(acr / max(float(r_paru), float(eps)))


def compute_iou_paru(
    heatmap: np.ndarray,
    lung_mask: np.ndarray,
    top_fraction: float = 0.30,
) -> float:
    """Hitung IoU-Paru antara top-30% piksel aktivasi tertinggi (B_tau) dan lung mask biner M.

    Sesuai AMBIG-7: ambang tau adalah kuantil ke-(1 - top_fraction) = 0.70 dari seluruh piksel
    peta panas, dan hanya piksel bernilai > 0 yang masuk ke B_tau (zero-map -> IoU = 0.0).
    """
    h = np.asarray(heatmap, dtype=np.float64)
    m = np.asarray(lung_mask) > 0
    assert h.shape == m.shape, f"Dimensi heatmap {h.shape} != lung_mask {m.shape}!"

    if float(h.max()) <= 0.0:
        return 0.0

    q = float(1.0 - top_fraction)
    tau = float(np.quantile(h, q))
    b_tau = (h >= tau) & (h > 0.0)

    inter = int(np.logical_and(b_tau, m).sum())
    union = int(np.logical_or(b_tau, m).sum())
    if union == 0:
        return 0.0
    return float(inter / union)


def assign_confusion_group(y_true: int, y_pred: int) -> str:
    """Kelompokkan prediksi biner ke dalam kategori TP, TN, FP, atau FN (Pneumonia = 1)."""
    yt = int(y_true)
    yp = int(y_pred)
    if yt == 1 and yp == 1:
        return "TP"
    if yt == 0 and yp == 0:
        return "TN"
    if yt == 0 and yp == 1:
        return "FP"
    return "FN"


def compute_localization_metrics_for_sample(
    heatmap: np.ndarray,
    lung_mask: np.ndarray,
    eps: float = 1e-6,
    top_fraction: float = 0.30,
) -> Dict[str, float]:
    """Hitung paket lengkap (acr, r_paru, acr_norm, iou_paru, e_in, e_out) untuk 1 citra."""
    h = np.asarray(heatmap, dtype=np.float64)
    m = (np.asarray(lung_mask) > 0).astype(np.float64)
    r_paru = float(m.mean())
    e_in = float(np.sum(h * m))
    e_total = float(np.sum(h))
    e_out = float(max(0.0, e_total - e_in))
    acr = compute_acr(h, m, eps=eps)
    acr_norm = compute_acr_norm(acr, r_paru, eps=eps)
    iou_paru = compute_iou_paru(h, m, top_fraction=top_fraction)
    return {
        "acr": acr,
        "r_paru_224": r_paru,
        "acr_norm": acr_norm,
        "iou_paru": iou_paru,
        "e_in": e_in,
        "e_out": e_out,
    }
