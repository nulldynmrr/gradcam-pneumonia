"""Modul visualisasi & ekspor tabel LaTeX untuk Gerbang 4–5 (Pelatihan, Klasifikasi, Grad-CAM).

Palet warna konsisten dengan `configs/pipeline_stages.yaml` (Aturan 2 konformitas):
- baseline_3ch : abu-abu   (#6E7B8B) — "Baseline 3-channel"
- hardmask_3ch : merah muda (#D97A96) — "Hard Masking 3-channel"
- fusion_4ch   : hijau mint (#4FB08C) — "Fusi 4-Channel (Usulan)"
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCHEME_LABELS: Dict[str, str] = {
    "baseline_3ch": "Baseline 3-channel",
    "hardmask_3ch": "Hard Masking 3-channel",
    "fusion_4ch": "Fusi 4-Channel (Usulan)",
}

SCHEME_COLORS: Dict[str, str] = {
    "baseline_3ch": "#6E7B8B",
    "hardmask_3ch": "#D97A96",
    "fusion_4ch": "#4FB08C",
}

SCHEME_ORDER = ("baseline_3ch", "hardmask_3ch", "fusion_4ch")


def _extract_contour_mask(mask_bin: np.ndarray) -> np.ndarray:
    m = (mask_bin > 0).astype(np.uint8)
    eroded = m.copy()
    eroded[1:-1, 1:-1] = (
        m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
    )
    return (m - eroded) > 0


def plot_training_curves_5seeds(
    history_df: pd.DataFrame,
    save_path: Optional[Path] = None,
    show: bool = False,
) -> plt.Figure:
    """Plot kurva validation loss lintas 5 random seed untuk ketiga konfigurasi (Skenario 1)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, scheme in zip(axes, SCHEME_ORDER):
        sub = history_df[history_df["scheme"] == scheme]
        color = SCHEME_COLORS[scheme]
        for seed, s_df in sub.groupby("seed", sort=True):
            s_df = s_df.sort_values("epoch")
            ax.plot(s_df["epoch"], s_df["val_loss"], alpha=0.8, linewidth=1.6, label=f"seed {seed}")
        ax.set_title(SCHEME_LABELS[scheme], fontweight="bold", color=color)
        ax.set_xlabel("Epoch")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8, frameon=True)
    axes[0].set_ylabel("Validation Loss (BCE)")
    fig.suptitle("Kurva Validation Loss Lintas 5 Random Seed — EfficientNet-B0", fontweight="bold", y=1.02)
    fig.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_classification_comparison_bars(
    agg_df: pd.DataFrame,
    stratum: str = "overall",
    metrics: Sequence[str] = ("auc_roc", "f1", "accuracy", "balanced_accuracy"),
    save_path: Optional[Path] = None,
    show: bool = False,
) -> plt.Figure:
    """Plot bar perbandingan metrik klasifikasi (mu +/- sigma lintas 5 seed) antar 3 konfigurasi."""
    sub = agg_df[agg_df["stratum"] == stratum].set_index("scheme")
    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 4.8))
    for i, scheme in enumerate(SCHEME_ORDER):
        if scheme not in sub.index:
            continue
        means = [float(sub.loc[scheme, f"{m}_mean"]) for m in metrics]
        stds = [float(sub.loc[scheme, f"{m}_std"]) for m in metrics]
        bars = ax.bar(
            x + (i - 1) * width,
            means,
            width=width,
            yerr=stds,
            capsize=4,
            color=SCHEME_COLORS[scheme],
            edgecolor="black",
            linewidth=0.6,
            label=SCHEME_LABELS[scheme],
        )
        for b, val in zip(bars, means):
            ax.text(
                b.get_x() + b.get_width() / 2,
                val + 0.012,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([m.upper().replace("_", " ") for m in metrics])
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Skor (Mean ± SD, 5 Seed)")
    ax.set_title(f"Perbandingan Performa Klasifikasi ({stratum}) — EfficientNet-B0", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_confusion_matrices_grid(
    per_seed_df: pd.DataFrame,
    stratum: str = "overall",
    save_path: Optional[Path] = None,
    show: bool = False,
) -> plt.Figure:
    """Plot rata-rata matriks konfusi 2x2 (mu +/- sigma lintas 5 seed) untuk 3 konfigurasi."""
    sub = per_seed_df[per_seed_df["stratum"] == stratum]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    for ax, scheme in zip(axes, SCHEME_ORDER):
        s_df = sub[sub["scheme"] == scheme]
        mat_mean = np.array(
            [
                [s_df["tn"].mean(), s_df["fp"].mean()],
                [s_df["fn"].mean(), s_df["tp"].mean()],
            ],
            dtype=np.float64,
        )
        mat_std = np.array(
            [
                [s_df["tn"].std(ddof=1) if len(s_df) > 1 else 0.0, s_df["fp"].std(ddof=1) if len(s_df) > 1 else 0.0],
                [s_df["fn"].std(ddof=1) if len(s_df) > 1 else 0.0, s_df["tp"].std(ddof=1) if len(s_df) > 1 else 0.0],
            ],
            dtype=np.float64,
        )
        im = ax.imshow(mat_mean, cmap="Blues")
        for r in range(2):
            for c in range(2):
                ax.text(
                    c,
                    r,
                    f"{mat_mean[r, c]:.1f}\n± {mat_std[r, c]:.1f}",
                    ha="center",
                    va="center",
                    fontsize=10,
                    fontweight="bold",
                    color="white" if mat_mean[r, c] > mat_mean.max() * 0.55 else "black",
                )
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Normal", "Pred Pneumonia"])
        ax.set_yticklabels(["Aktual Normal", "Aktual Pneumonia"])
        ax.set_title(SCHEME_LABELS[scheme], fontweight="bold")
    fig.suptitle(f"Matriks Konfusi Rata-rata Lintas 5 Seed ({stratum})", fontweight="bold", y=1.02)
    fig.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_localization_comparison(
    agg_loc_df: pd.DataFrame,
    save_path: Optional[Path] = None,
    show: bool = False,
) -> plt.Figure:
    """Plot perbandingan ACR & IoU-Paru (Skenario 2) lintas 3 konfigurasi."""
    sub = agg_loc_df.set_index("scheme")
    metrics = ("acr", "iou_paru")
    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for i, scheme in enumerate(SCHEME_ORDER):
        if scheme not in sub.index:
            continue
        means = [float(sub.loc[scheme, f"{m}_mean"]) for m in metrics]
        stds = [float(sub.loc[scheme, f"{m}_std"]) for m in metrics]
        bars = ax.bar(
            x + (i - 1) * width,
            means,
            width=width,
            yerr=stds,
            capsize=4,
            color=SCHEME_COLORS[scheme],
            edgecolor="black",
            linewidth=0.6,
            label=SCHEME_LABELS[scheme],
        )
        for b, val in zip(bars, means):
            ax.text(
                b.get_x() + b.get_width() / 2,
                val + 0.015,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(["ACR (Metrik Utama)", "IoU-Paru Top-30% (Pelengkap)"])
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Skor Lokalisasi (Mean ± SD, 5 Seed)")
    ax.set_title("Perbandingan Ketepatan Lokalisasi Grad-CAM — EfficientNet-B0", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def plot_gradcam_overlay_comparison(
    samples: List[Dict[str, object]],
    save_path: Optional[Path] = None,
    show: bool = False,
) -> plt.Figure:
    """Plot grid overlay CXR + kontur paru hijau + peta panas Grad-CAM lintas 3 konfigurasi.

    Setiap item dalam `samples` memuat:
      `title`, `image_224`, `mask_224`, serta dict `heatmaps` dan `metrics` untuk 3 skema.
    """
    n_rows = len(samples)
    fig, axes = plt.subplots(n_rows, 4, figsize=(14.5, 3.6 * max(1, n_rows)))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, item in enumerate(samples):
        img = np.asarray(item["image_224"], dtype=np.float32)
        mask = np.asarray(item["mask_224"], dtype=np.uint8)
        contour = _extract_contour_mask(mask)

        # Kolom 0: Citra asli + kontur paru
        ax0 = axes[r, 0]
        rgb0 = np.stack([img, img, img], axis=-1)
        rgb0[contour] = [0.0, 1.0, 0.2]
        ax0.imshow(np.clip(rgb0, 0.0, 1.0))
        ax0.set_title(str(item["title"]), fontsize=9, fontweight="bold")
        ax0.axis("off")

        heatmaps: Dict[str, np.ndarray] = item["heatmaps"]  # type: ignore[assignment]
        metrics: Dict[str, Dict[str, float]] = item["metrics"]  # type: ignore[assignment]

        for c, scheme in enumerate(SCHEME_ORDER, start=1):
            ax = axes[r, c]
            hm = np.asarray(heatmaps[scheme], dtype=np.float32)
            ax.imshow(img, cmap="gray")
            ax.imshow(hm, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
            # Gambar kontur paru hijau tipis di atas overlay
            contour_rgba = np.zeros((img.shape[0], img.shape[1], 4), dtype=np.float32)
            contour_rgba[contour] = [0.0, 1.0, 0.25, 0.9]
            ax.imshow(contour_rgba)
            m_info = metrics[scheme]
            ax.set_title(
                f"{SCHEME_LABELS[scheme]}\nACR={m_info['acr']:.3f} | IoU={m_info['iou_paru']:.3f}",
                fontsize=8.5,
            )
            ax.axis("off")

    fig.suptitle("Perbandingan Visual Overlay Grad-CAM & Kontur Paru (D_test)", fontweight="bold", y=1.01)
    fig.tight_layout()
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def _escape_latex(val: object, float_fmt: str = "%.4f") -> str:
    if isinstance(val, (float, np.floating)):
        if np.isnan(val):
            return "--"
        s = float_fmt % float(val)
    else:
        s = str(val)
    for ch, rep in (("\\", "\\textbackslash{}"), ("_", "\\_"), ("%", "\\%"), ("&", "\\&"), ("#", "\\#")):
        s = s.replace(ch, rep)
    return s


def export_latex_table(
    df: pd.DataFrame,
    caption: str,
    label: str,
    out_tex_path: Path,
    float_fmt: str = "%.4f",
) -> Path:
    """Ekspor DataFrame ke berkas `.tex` murni Python (tanpa ketergantungan jinja2)."""
    out_tex_path = Path(out_tex_path)
    out_tex_path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(df.columns)
    col_spec = "l" + "c" * max(0, len(cols) - 1)
    header = " & ".join(f"\\textbf{{{_escape_latex(c, float_fmt)}}}" for c in cols) + " \\\\"
    rows_tex = []
    for _, r in df.iterrows():
        cells = [_escape_latex(r[c], float_fmt) for c in cols]
        rows_tex.append(" & ".join(cells) + " \\\\")
    body = (
        f"\\begin{{tabular}}{{{col_spec}}}\n"
        "\\hline\n"
        f"{header}\n"
        "\\hline\n"
        + "\n".join(rows_tex)
        + "\n\\hline\n"
        "\\end{tabular}\n"
    )
    tex = (
        "\\begin{table}[H]\n"
        "\\centering\n"
        f"\\caption{{{caption}}}\n"
        f"\\label{{{label}}}\n"
        "\\footnotesize\n"
        f"{body}"
        "\\end{table}\n"
    )
    out_tex_path.write_text(tex, encoding="utf-8")
    return out_tex_path
