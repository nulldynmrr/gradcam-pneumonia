"""Modul agregasi metrik lintas 5 random seed, agregasi tingkat pasien, & evaluasi kestabilan.

Mengacu pada Proposal Bab III §3.5.1–§3.5.2 & AMBIG-10:
- Skenario 1 (Kestabilan / RM1): 5 seed konvergen tanpa NaN val-loss dan sigma AUC <= 0.010.
- Agregasi tingkat pasien: untuk pasien dengan >1 citra, rata-ratakan probabilitas / ACR / IoU
  per pasien pada tiap seed, lalu rata-ratakan lintas 5 seed (AMBIG-10).
- Skenario 3: pemecahan metrik lokalisasi pada kelompok TP, TN, FP, FN (minimal n >= 5/seed).
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd


def aggregate_seed_metrics(
    per_seed_df: pd.DataFrame,
    group_cols: Sequence[str],
    metric_cols: Sequence[str],
) -> pd.DataFrame:
    """Hitung mean (mu) dan sample std (sigma, ddof=1) lintas 5 seed untuk tiap grup."""
    rows: List[Dict[str, Any]] = []
    for keys, sub in per_seed_df.groupby(list(group_cols), sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rec: Dict[str, Any] = {col: val for col, val in zip(group_cols, keys)}
        rec["n_seeds"] = int(len(sub))
        for m in metric_cols:
            vals = pd.to_numeric(sub[m], errors="coerce").dropna().to_numpy(dtype=np.float64)
            rec[f"{m}_mean"] = float(np.mean(vals)) if len(vals) > 0 else float("nan")
            rec[f"{m}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        rows.append(rec)
    return pd.DataFrame(rows)


def aggregate_predictions_to_patient_level(
    per_image_preds_df: pd.DataFrame,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Agregasi prediksi lintas citra dan lintas 5 seed menjadi 1 baris per `(scheme, group_id)`.

    Langkah AMBIG-10:
    1. Per `(scheme, seed, group_id)`: rata-ratakan `prob` dan `logit` untuk pasien multi-citra.
    2. Per `(scheme, group_id)`: rata-ratakan `prob` dan `logit` lintas 5 seed.
    3. Prediksi biner pasien ditetapkan dengan threshold 0.5 pada probabilitas rata-rata.
    """
    df = per_image_preds_df.copy()
    if "split" in df.columns:
        splits = set(df["split"].astype(str).str.lower().unique())
        if splits != {"test"}:
            raise AssertionError(
                f"Agregasi tingkat pasien tahap 5 hanya boleh memakai D_test, ditemukan {splits}!"
            )

    if "group_id" not in df.columns:
        df["group_id"] = df["patient_id"].astype(str)

    # Cek label konsisten per pasien
    lbl_nunique = df.groupby("group_id")["label_id"].nunique()
    assert (lbl_nunique == 1).all(), "Ditemukan pasien dengan label ganda!"

    # Tahap 1: per (scheme, seed, group_id)
    per_seed_patient = (
        df.groupby(["scheme", "seed", "group_id"], as_index=False)
        .agg(
            patient_id=("patient_id", "first"),
            source=("source", "first"),
            view_position=("view_position", "first"),
            label_id=("label_id", "first"),
            n_images=("image_id", "count"),
            prob=("prob", "mean"),
            logit=("logit", "mean"),
        )
    )

    # Tahap 2: rata-rata lintas 5 seed per (scheme, group_id)
    patient_df = (
        per_seed_patient.groupby(["scheme", "group_id"], as_index=False)
        .agg(
            patient_id=("patient_id", "first"),
            source=("source", "first"),
            view_position=("view_position", "first"),
            label_id=("label_id", "first"),
            n_images=("n_images", "first"),
            n_seeds=("seed", "nunique"),
            prob=("prob", "mean"),
            prob_std_seeds=("prob", "std"),
            logit=("logit", "mean"),
        )
    )
    patient_df["prob_std_seeds"] = patient_df["prob_std_seeds"].fillna(0.0)
    patient_df["pred"] = (patient_df["prob"] >= float(threshold)).astype(int)
    return patient_df


def aggregate_localization_to_patient_level(
    per_image_loc_df: pd.DataFrame,
) -> pd.DataFrame:
    """Agregasi skor lokalisasi Grad-CAM (ACR, ACR_norm, IoU-Paru) per pasien lintas 5 seed."""
    df = per_image_loc_df.copy()
    if "split" in df.columns:
        splits = set(df["split"].astype(str).str.lower().unique())
        if splits != {"test"}:
            raise AssertionError(
                f"Agregasi lokalisasi tahap 5 hanya boleh memakai D_test, ditemukan {splits}!"
            )

    if "group_id" not in df.columns:
        df["group_id"] = df["patient_id"].astype(str)

    per_seed_patient = (
        df.groupby(["scheme", "seed", "group_id"], as_index=False)
        .agg(
            patient_id=("patient_id", "first"),
            source=("source", "first"),
            view_position=("view_position", "first"),
            label_id=("label_id", "first"),
            n_images=("image_id", "count"),
            acr=("acr", "mean"),
            acr_norm=("acr_norm", "mean"),
            iou_paru=("iou_paru", "mean"),
            r_paru_224=("r_paru_224", "mean"),
        )
    )

    patient_df = (
        per_seed_patient.groupby(["scheme", "group_id"], as_index=False)
        .agg(
            patient_id=("patient_id", "first"),
            source=("source", "first"),
            view_position=("view_position", "first"),
            label_id=("label_id", "first"),
            n_images=("n_images", "first"),
            n_seeds=("seed", "nunique"),
            acr=("acr", "mean"),
            acr_std_seeds=("acr", "std"),
            acr_norm=("acr_norm", "mean"),
            iou_paru=("iou_paru", "mean"),
            iou_paru_std_seeds=("iou_paru", "std"),
            r_paru_224=("r_paru_224", "mean"),
        )
    )
    patient_df["acr_std_seeds"] = patient_df["acr_std_seeds"].fillna(0.0)
    patient_df["iou_paru_std_seeds"] = patient_df["iou_paru_std_seeds"].fillna(0.0)
    return patient_df


def aggregate_localization_by_confusion_group(
    per_image_loc_df: pd.DataFrame,
    min_n_per_seed: int = 5,
) -> pd.DataFrame:
    """Ringkas ACR, ACR_norm, & IoU-Paru pada kelompok TP, TN, FP, FN (Skenario 3, n >= 5/seed)."""
    per_seed_rows: List[Dict[str, Any]] = []
    for (scheme, seed, grp), sub in per_image_loc_df.groupby(["scheme", "seed", "conf_group"], sort=True):
        per_seed_rows.append({
            "scheme": str(scheme),
            "seed": int(seed),
            "conf_group": str(grp),
            "n_images": int(len(sub)),
            "meets_min_n": bool(len(sub) >= int(min_n_per_seed)),
            "acr": float(sub["acr"].mean()),
            "acr_norm": float(sub["acr_norm"].mean()),
            "iou_paru": float(sub["iou_paru"].mean()),
        })
    per_seed_grp = pd.DataFrame(per_seed_rows)
    if per_seed_grp.empty:
        return pd.DataFrame()

    agg_rows: List[Dict[str, Any]] = []
    for (scheme, grp), sub in per_seed_grp.groupby(["scheme", "conf_group"], sort=True):
        valid_sub = sub[sub["meets_min_n"]]
        agg_rows.append({
            "scheme": str(scheme),
            "conf_group": str(grp),
            "n_seeds_total": int(len(sub)),
            "n_seeds_meeting_min_n": int(len(valid_sub)),
            "min_n_across_seeds": int(sub["n_images"].min()),
            "mean_n_per_seed": float(sub["n_images"].mean()),
            "acr_mean": float(sub["acr"].mean()),
            "acr_std": float(sub["acr"].std(ddof=1)) if len(sub) > 1 else 0.0,
            "acr_norm_mean": float(sub["acr_norm"].mean()),
            "acr_norm_std": float(sub["acr_norm"].std(ddof=1)) if len(sub) > 1 else 0.0,
            "iou_paru_mean": float(sub["iou_paru"].mean()),
            "iou_paru_std": float(sub["iou_paru"].std(ddof=1)) if len(sub) > 1 else 0.0,
            "all_seeds_meet_min_n": bool((sub["n_images"] >= int(min_n_per_seed)).all()),
        })
    return pd.DataFrame(agg_rows)


def evaluate_training_stability(
    run_summaries_df: pd.DataFrame,
    test_metrics_per_seed_df: pd.DataFrame,
    sigma_auc_max: float = 0.010,
    expected_n_seeds: int = 5,
) -> pd.DataFrame:
    """Evaluasi kriteria kestabilan Skenario 1 (RM1): konvergen tanpa NaN & sigma AUC <= 0.010."""
    rows: List[Dict[str, Any]] = []
    for scheme, r_sub in run_summaries_df.groupby("scheme", sort=True):
        t_sub = test_metrics_per_seed_df[
            (test_metrics_per_seed_df["scheme"] == scheme)
            & (test_metrics_per_seed_df["stratum"] == "overall")
        ]
        n_completed = int((r_sub["status"] == "COMPLETED").sum())
        any_nan = bool(r_sub["has_nan_loss"].astype(bool).any())
        auc_vals = t_sub["auc_roc"].dropna().to_numpy(dtype=np.float64)
        auc_mean = float(np.mean(auc_vals)) if len(auc_vals) > 0 else float("nan")
        auc_std = float(np.std(auc_vals, ddof=1)) if len(auc_vals) > 1 else 0.0

        f1_vals = t_sub["f1"].dropna().to_numpy(dtype=np.float64)
        f1_mean = float(np.mean(f1_vals)) if len(f1_vals) > 0 else float("nan")
        f1_std = float(np.std(f1_vals, ddof=1)) if len(f1_vals) > 1 else 0.0

        is_stable = (
            (n_completed == int(expected_n_seeds))
            and (not any_nan)
            and np.isfinite(auc_std)
            and (auc_std <= float(sigma_auc_max))
        )
        rows.append({
            "scheme": str(scheme),
            "n_seeds_completed": n_completed,
            "any_nan_loss": any_nan,
            "mean_best_epoch": float(r_sub["best_epoch"].mean()),
            "mean_best_val_loss": float(r_sub["best_val_loss"].mean()),
            "test_auc_mean": auc_mean,
            "test_auc_std": auc_std,
            "test_f1_mean": f1_mean,
            "test_f1_std": f1_std,
            "sigma_auc_threshold": float(sigma_auc_max),
            "stability_verdict": "STABIL" if is_stable else "TIDAK STABIL",
        })
    return pd.DataFrame(rows)
