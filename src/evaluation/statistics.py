"""Uji statistik inferensial & evaluasi otomatis Hipotesis 1 dan Hipotesis 2 (Bab III §3.5.2).

Kontrak statistik terkunci (Metodologi.tex §3.5.2, AMBIG-8, AMBIG-11, AMBIG-16):
- Unit analisis: pasien (`group_id`), 1 skor rata-rata lintas 5 seed per pasien per konfigurasi.
- Hipotesis 1 (AUC-ROC & F1-score):
  * Paired Percentile Bootstrap 95% (B=1000, stratified patient-level resampling).
  * H1(a): batas bawah CI (fusion_4ch - baseline_3ch) > -0.010 untuk AUC DAN F1.
  * H1(b): batas bawah CI (fusion_4ch - hardmask_3ch) > 0 DAN p_Holm < 0.05 (keluarga {AUC, F1})
           untuk AUC DAN F1.
- Hipotesis 2 (ACR & IoU-Paru):
  * Wilcoxon signed-rank berpasangan dua sisi + Holm-Bonferroni (alpha=0.05, keluarga {ACR, IoU-Paru})
    + Paired Percentile Bootstrap 95% (B=1000) pada tingkat pasien.
  * H2 DITERIMA jika (fusion_4ch - baseline_3ch) memenuhi:
    delta_ACR >= +0.020, delta_IoU >= +0.010, batas bawah CI > 0, dan p_Holm < 0.05 untuk keduanya.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Hitung p-value terkoreksi Holm-Bonferroni (step-down) dalam rentang [0, 1]."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    adj_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = float(p[idx]) * (m - rank)
        running_max = max(running_max, val)
        adj_sorted[rank] = min(1.0, running_max)
    adj = np.empty(m, dtype=np.float64)
    for rank, idx in enumerate(order):
        adj[idx] = adj_sorted[rank]
    return [float(x) for x in adj]


def _align_patient_frames(df_a: pd.DataFrame, df_b: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Selaraskan dua DataFrame tingkat pasien berdasarkan `group_id` yang persis sama urutannya."""
    a = df_a.set_index("group_id")
    b = df_b.set_index("group_id")
    common = sorted(set(a.index) & set(b.index))
    if len(common) == 0:
        raise ValueError("Tidak ada `group_id` pasien berpasangan di antara kedua konfigurasi!")
    assert len(common) == len(a) == len(b), (
        f"Himpunan pasien tidak identik: A={len(a)}, B={len(b)}, irisan={len(common)}!"
    )
    a_al = a.loc[common].reset_index()
    b_al = b.loc[common].reset_index()
    assert (a_al["label_id"].to_numpy() == b_al["label_id"].to_numpy()).all(), (
        "Label pasien tidak cocok antar konfigurasi berpasangan!"
    )
    return a_al, b_al


def _metric_auc(y_true: np.ndarray, probs: np.ndarray) -> float:
    return float(roc_auc_score(y_true, probs))


def _metric_f1(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> float:
    pred = (probs >= threshold).astype(int)
    tp = int(np.sum((y_true == 1) & (pred == 1)))
    fp = int(np.sum((y_true == 0) & (pred == 1)))
    fn = int(np.sum((y_true == 1) & (pred == 0)))
    denom = 2 * tp + fp + fn
    return float((2 * tp) / denom) if denom > 0 else 0.0


def paired_patient_bootstrap_classification_diff(
    patient_df_a: pd.DataFrame,
    patient_df_b: pd.DataFrame,
    metric_name: str,
    B: int = 1000,
    ci_level: float = 0.95,
    threshold: float = 0.5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired Percentile Bootstrap tingkat pasien bertingkat kelas (AMBIG-16) untuk AUC / F1."""
    a, b = _align_patient_frames(patient_df_a, patient_df_b)
    y = a["label_id"].to_numpy(dtype=int)
    pa = a["prob"].to_numpy(dtype=np.float64)
    pb = b["prob"].to_numpy(dtype=np.float64)

    if metric_name == "auc_roc":
        fn: Callable[[np.ndarray, np.ndarray], float] = _metric_auc
    elif metric_name == "f1":
        fn = lambda yt, pr: _metric_f1(yt, pr, threshold=threshold)
    else:
        raise ValueError(f"Metrik klasifikasi tidak didukung: {metric_name}")

    val_a = fn(y, pa)
    val_b = fn(y, pb)
    diff_obs = float(val_a - val_b)

    idx_neg = np.where(y == 0)[0]
    idx_pos = np.where(y == 1)[0]
    if len(idx_neg) == 0 or len(idx_pos) == 0:
        raise ValueError("Bootstrap bertingkat membutuhkan kedua kelas (Normal & Pneumonia) pada data pasien!")

    rng = np.random.default_rng(int(seed))
    diffs = np.empty(int(B), dtype=np.float64)
    for i in range(int(B)):
        s_neg = rng.choice(idx_neg, size=len(idx_neg), replace=True)
        s_pos = rng.choice(idx_pos, size=len(idx_pos), replace=True)
        idx = np.concatenate([s_neg, s_pos])
        diffs[i] = fn(y[idx], pa[idx]) - fn(y[idx], pb[idx])

    alpha_tail = (1.0 - float(ci_level)) / 2.0
    ci_low = float(np.quantile(diffs, alpha_tail))
    ci_high = float(np.quantile(diffs, 1.0 - alpha_tail))

    # p-value empiris dua sisi berpasangan dengan koreksi kontinuitas (B + 1)
    n_le0 = int(np.sum(diffs <= 0.0))
    n_ge0 = int(np.sum(diffs >= 0.0))
    p_two_sided = float(min(1.0, 2.0 * (min(n_le0, n_ge0) + 1) / (int(B) + 1)))

    return {
        "metric": metric_name,
        "n_patients": int(len(y)),
        "value_a": float(val_a),
        "value_b": float(val_b),
        "diff_obs": diff_obs,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_raw": p_two_sided,
        "B": int(B),
    }


def paired_patient_wilcoxon_and_bootstrap(
    patient_df_a: pd.DataFrame,
    patient_df_b: pd.DataFrame,
    col_name: str,
    B: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    """Wilcoxon signed-rank berpasangan dua sisi + Paired Bootstrap 95% CI tingkat pasien."""
    a, b = _align_patient_frames(patient_df_a, patient_df_b)
    y = a["label_id"].to_numpy(dtype=int)
    va = a[col_name].to_numpy(dtype=np.float64)
    vb = b[col_name].to_numpy(dtype=np.float64)
    diffs_pat = va - vb

    mean_a = float(np.mean(va))
    mean_b = float(np.mean(vb))
    mean_diff = float(np.mean(diffs_pat))
    median_diff = float(np.median(diffs_pat))

    if np.allclose(diffs_pat, 0.0):
        w_stat, p_raw = 0.0, 1.0
    else:
        res = wilcoxon(va, vb, alternative="two-sided", zero_method="wilcox")
        w_stat = float(res.statistic)
        p_raw = float(res.pvalue)

    # Bootstrap bertingkat kelas pada selisih rata-rata berpasangan tingkat pasien
    idx_neg = np.where(y == 0)[0]
    idx_pos = np.where(y == 1)[0]
    rng = np.random.default_rng(int(seed))
    boot_means = np.empty(int(B), dtype=np.float64)
    for i in range(int(B)):
        if len(idx_neg) > 0 and len(idx_pos) > 0:
            s_neg = rng.choice(idx_neg, size=len(idx_neg), replace=True)
            s_pos = rng.choice(idx_pos, size=len(idx_pos), replace=True)
            idx = np.concatenate([s_neg, s_pos])
        else:
            idx = rng.choice(len(diffs_pat), size=len(diffs_pat), replace=True)
        boot_means[i] = float(np.mean(diffs_pat[idx]))

    alpha_tail = (1.0 - float(ci_level)) / 2.0
    ci_low = float(np.quantile(boot_means, alpha_tail))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha_tail))

    return {
        "metric": col_name,
        "n_patients": int(len(diffs_pat)),
        "mean_a": mean_a,
        "mean_b": mean_b,
        "diff_mean": mean_diff,
        "diff_median": median_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "wilcoxon_stat": w_stat,
        "p_raw": p_raw,
        "B": int(B),
    }


def evaluate_hypothesis_1(
    patient_preds_by_scheme: Dict[str, pd.DataFrame],
    B: int = 1000,
    alpha: float = 0.05,
    noninf_margin: float = -0.010,
    threshold: float = 0.5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluasi lengkap Hipotesis 1 (AUC-ROC & F1-score) dan kembalikan verdict DITERIMA/DITOLAK."""
    df_fus = patient_preds_by_scheme["fusion_4ch"]
    df_base = patient_preds_by_scheme["baseline_3ch"]
    df_hard = patient_preds_by_scheme["hardmask_3ch"]

    # H1(a): Non-inferioritas fusion_4ch vs baseline_3ch (CI_low > -0.010 untuk AUC & F1)
    h1a_auc = paired_patient_bootstrap_classification_diff(
        df_fus, df_base, "auc_roc", B=B, threshold=threshold, seed=seed
    )
    h1a_f1 = paired_patient_bootstrap_classification_diff(
        df_fus, df_base, "f1", B=B, threshold=threshold, seed=seed + 1
    )
    h1a_auc["comparison"] = "fusion_4ch - baseline_3ch"
    h1a_f1["comparison"] = "fusion_4ch - baseline_3ch"
    h1a_auc["p_holm"] = float("nan")
    h1a_f1["p_holm"] = float("nan")
    h1a_auc["criterion"] = f"CI_low > {noninf_margin:.3f}"
    h1a_f1["criterion"] = f"CI_low > {noninf_margin:.3f}"
    h1a_auc["passed"] = bool(h1a_auc["ci_low"] > float(noninf_margin))
    h1a_f1["passed"] = bool(h1a_f1["ci_low"] > float(noninf_margin))

    # H1(b): Superioritas fusion_4ch vs hardmask_3ch (CI_low > 0 & p_Holm < alpha untuk AUC & F1)
    h1b_auc = paired_patient_bootstrap_classification_diff(
        df_fus, df_hard, "auc_roc", B=B, threshold=threshold, seed=seed + 2
    )
    h1b_f1 = paired_patient_bootstrap_classification_diff(
        df_fus, df_hard, "f1", B=B, threshold=threshold, seed=seed + 3
    )
    p_holm_h1b = holm_bonferroni([h1b_auc["p_raw"], h1b_f1["p_raw"]])
    h1b_auc["comparison"] = "fusion_4ch - hardmask_3ch"
    h1b_f1["comparison"] = "fusion_4ch - hardmask_3ch"
    h1b_auc["p_holm"] = p_holm_h1b[0]
    h1b_f1["p_holm"] = p_holm_h1b[1]
    h1b_auc["criterion"] = f"CI_low > 0 & p_Holm < {alpha}"
    h1b_f1["criterion"] = f"CI_low > 0 & p_Holm < {alpha}"
    h1b_auc["passed"] = bool((h1b_auc["ci_low"] > 0.0) and (h1b_auc["p_holm"] < float(alpha)))
    h1b_f1["passed"] = bool((h1b_f1["ci_low"] > 0.0) and (h1b_f1["p_holm"] < float(alpha)))

    all_passed = all(r["passed"] for r in (h1a_auc, h1a_f1, h1b_auc, h1b_f1))
    verdict = "DITERIMA" if all_passed else "DITOLAK"

    notes: List[str] = []
    if not (h1a_auc["passed"] and h1a_f1["passed"]):
        notes.append("Kriteria non-inferioritas terhadap Baseline 3-channel (CI_low > -0.010) belum terpenuhi penuh.")
    if not (h1b_auc["passed"] and h1b_f1["passed"]):
        if h1b_auc["diff_obs"] > 0 or h1b_f1["diff_obs"] > 0:
            notes.append(
                "Selisih terhadap Hard Masking 3-channel bernilai positif namun belum memenuhi seluruh batas "
                "signifikansi CI_low > 0 & p_Holm < 0.05; dilaporkan sebagai temuan empiris sesuai Bab III §3.5.2."
            )
        else:
            notes.append("Kriteria keunggulan terhadap Hard Masking 3-channel tidak terpenuhi.")
    if not notes:
        notes.append("Seluruh kriteria Hipotesis 1 (non-inferioritas vs Baseline & keunggulan vs Hard Masking) terpenuhi.")

    details_df = pd.DataFrame([h1a_auc, h1a_f1, h1b_auc, h1b_f1])
    details_df["hypothesis"] = "H1"
    details_df["verdict"] = verdict
    return {
        "hypothesis": "H1",
        "verdict": verdict,
        "h1a_noninferior_vs_baseline": bool(h1a_auc["passed"] and h1a_f1["passed"]),
        "h1b_superior_vs_hardmask": bool(h1b_auc["passed"] and h1b_f1["passed"]),
        "notes": " ".join(notes),
        "details_df": details_df,
    }


def evaluate_hypothesis_2(
    patient_loc_by_scheme: Dict[str, pd.DataFrame],
    B: int = 1000,
    alpha: float = 0.05,
    delta_acr_min: float = 0.020,
    delta_iou_min: float = 0.010,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluasi lengkap Hipotesis 2 (ACR & IoU-Paru) + perbandingan deskriptif ACR_norm & Hard Masking."""
    df_fus = patient_loc_by_scheme["fusion_4ch"]
    df_base = patient_loc_by_scheme["baseline_3ch"]
    df_hard = patient_loc_by_scheme["hardmask_3ch"]

    h2_acr = paired_patient_wilcoxon_and_bootstrap(df_fus, df_base, "acr", B=B, seed=seed)
    h2_iou = paired_patient_wilcoxon_and_bootstrap(df_fus, df_base, "iou_paru", B=B, seed=seed + 1)
    p_holm_h2 = holm_bonferroni([h2_acr["p_raw"], h2_iou["p_raw"]])

    h2_acr["comparison"] = "fusion_4ch - baseline_3ch"
    h2_iou["comparison"] = "fusion_4ch - baseline_3ch"
    h2_acr["p_holm"] = p_holm_h2[0]
    h2_iou["p_holm"] = p_holm_h2[1]
    h2_acr["criterion"] = f"diff >= +{delta_acr_min:.3f} & CI_low > 0 & p_Holm < {alpha}"
    h2_iou["criterion"] = f"diff >= +{delta_iou_min:.3f} & CI_low > 0 & p_Holm < {alpha}"

    h2_acr["passed"] = bool(
        (h2_acr["diff_mean"] >= float(delta_acr_min))
        and (h2_acr["ci_low"] > 0.0)
        and (h2_acr["p_holm"] < float(alpha))
    )
    h2_iou["passed"] = bool(
        (h2_iou["diff_mean"] >= float(delta_iou_min))
        and (h2_iou["ci_low"] > 0.0)
        and (h2_iou["p_holm"] < float(alpha))
    )

    verdict = "DITERIMA" if (h2_acr["passed"] and h2_iou["passed"]) else "DITOLAK"

    # Perbandingan deskriptif tambahan (AMBIG-12 & Bab III §3.5.2)
    desc_acr_norm = paired_patient_wilcoxon_and_bootstrap(df_fus, df_base, "acr_norm", B=B, seed=seed + 2)
    desc_acr_norm["comparison"] = "fusion_4ch - baseline_3ch (deskriptif)"
    desc_acr_norm["p_holm"] = float("nan")
    desc_acr_norm["criterion"] = "deskriptif (AMBIG-12)"
    desc_acr_norm["passed"] = True

    desc_vs_hard_acr = paired_patient_wilcoxon_and_bootstrap(df_fus, df_hard, "acr", B=B, seed=seed + 3)
    desc_vs_hard_acr["comparison"] = "fusion_4ch - hardmask_3ch (deskriptif)"
    desc_vs_hard_acr["p_holm"] = float("nan")
    desc_vs_hard_acr["criterion"] = "deskriptif (Bab III §3.5.2)"
    desc_vs_hard_acr["passed"] = True

    desc_vs_hard_iou = paired_patient_wilcoxon_and_bootstrap(df_fus, df_hard, "iou_paru", B=B, seed=seed + 4)
    desc_vs_hard_iou["comparison"] = "fusion_4ch - hardmask_3ch (deskriptif)"
    desc_vs_hard_iou["p_holm"] = float("nan")
    desc_vs_hard_iou["criterion"] = "deskriptif (Bab III §3.5.2)"
    desc_vs_hard_iou["passed"] = True

    details_df = pd.DataFrame([h2_acr, h2_iou])
    details_df["hypothesis"] = "H2"
    details_df["verdict"] = verdict

    descriptive_df = pd.DataFrame([desc_acr_norm, desc_vs_hard_acr, desc_vs_hard_iou])
    notes = (
        "Seluruh kriteria Hipotesis 2 (kenaikan ACR >= +0.020, IoU-Paru >= +0.010, CI_low > 0, p_Holm < 0.05) terpenuhi."
        if verdict == "DITERIMA"
        else "Salah satu atau kedua kriteria ambang/signifikansi Hipotesis 2 (ACR / IoU-Paru vs Baseline) belum terpenuhi."
    )
    return {
        "hypothesis": "H2",
        "verdict": verdict,
        "acr_passed": bool(h2_acr["passed"]),
        "iou_passed": bool(h2_iou["passed"]),
        "notes": notes,
        "details_df": details_df,
        "descriptive_df": descriptive_df,
    }
