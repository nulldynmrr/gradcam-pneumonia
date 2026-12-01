"""Metrik evaluasi performa klasifikasi biner (Kajian Pustaka §2.6.1 & Metodologi §3.5.2).

Metrik utama    : AUC-ROC, F1-score.
Metrik pendukung: Akurasi, Presisi, Recall (Sensitivitas), Spesifisitas, Balanced Accuracy.
Kelas positif   : Pneumonia (label_id = 1), ambang keputusan default = 0.5.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def compute_binary_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Hitung seluruh metrik klasifikasi biner & komponen matriks konfusi (TP, TN, FP, FN)."""
    yt = np.asarray(y_true, dtype=int).ravel()
    yp_prob = np.asarray(y_prob, dtype=np.float64).ravel()
    assert len(yt) == len(yp_prob) and len(yt) > 0, "Input y_true dan y_prob harus sama panjang & tidak kosong!"

    yp = (yp_prob >= float(threshold)).astype(int)

    tp = int(np.sum((yt == 1) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    n = int(len(yt))

    accuracy = float((tp + tn) / n)
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    balanced_accuracy = float(0.5 * (recall + specificity))
    f1 = float((2 * tp) / (2 * tp + fp + fn)) if (2 * tp + fp + fn) > 0 else 0.0
    auc_roc = float(roc_auc_score(yt, yp_prob)) if len(np.unique(yt)) == 2 else float("nan")

    return {
        "n_samples": n,
        "auc_roc": auc_roc,
        "f1": f1,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "balanced_accuracy": balanced_accuracy,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def compute_confusion_matrix_df(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    """Bangun tabel matriks konfusi 2x2 berlabel jelas (Aturan 4 konformitas)."""
    yt = np.asarray(y_true, dtype=int).ravel()
    yp = np.asarray(y_pred, dtype=int).ravel()
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    tp = int(np.sum((yt == 1) & (yp == 1)))
    return pd.DataFrame(
        [
            {"actual": "Normal (0)", "pred_Normal": tn, "pred_Pneumonia": fp},
            {"actual": "Pneumonia (1)", "pred_Normal": fn, "pred_Pneumonia": tp},
        ]
    )


def evaluate_predictions_by_strata(
    pred_df: pd.DataFrame,
    threshold: float = 0.5,
    enforce_test_only: bool = True,
) -> pd.DataFrame:
    """Evaluasi metrik klasifikasi pada keseluruhan D_test, per sumber (Kermany/RSNA), & AP/PA RSNA."""
    if enforce_test_only and "split" in pred_df.columns:
        splits = set(pred_df["split"].astype(str).str.lower().unique())
        if splits != {"test"}:
            raise AssertionError(
                f"Pelanggaran Aturan Panah Merah: evaluasi klasifikasi tahap 5 hanya boleh D_test, ditemukan {splits}!"
            )

    rows: List[Dict[str, Any]] = []

    def _add(stratum: str, sub: pd.DataFrame) -> None:
        if sub.empty:
            return
        m = compute_binary_classification_metrics(
            sub["label_id"].to_numpy(), sub["prob"].to_numpy(), threshold=threshold
        )
        m["stratum"] = stratum
        rows.append(m)

    _add("overall", pred_df)

    if "source" in pred_df.columns:
        for src in sorted(pred_df["source"].astype(str).str.lower().unique()):
            _add(f"source_{src}", pred_df[pred_df["source"].astype(str).str.lower() == src])

        if "view_position" in pred_df.columns:
            rsna_sub = pred_df[pred_df["source"].astype(str).str.lower() == "rsna"]
            for view in ("AP", "PA"):
                v_sub = rsna_sub[rsna_sub["view_position"].astype(str).str.upper() == view]
                if not v_sub.empty:
                    _add(f"rsna_{view}", v_sub)

    cols = [
        "stratum",
        "n_samples",
        "auc_roc",
        "f1",
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "balanced_accuracy",
        "tp",
        "tn",
        "fp",
        "fn",
    ]
    return pd.DataFrame(rows)[cols]
