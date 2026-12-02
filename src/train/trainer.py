"""Trainer deterministik FP32 untuk EfficientNet-B0 lintas 3 konfigurasi x 5 random seed.

Mengacu pada Proposal Bab III §3.4, Tabel 3.2, Algoritma 3.1, & SPEC_FROM_PROPOSAL (M3, M4):
- Optimizer: AdamW (lr=1e-4 tetap, weight_decay=1e-4), TANPA learning rate scheduler.
- Loss function: BCEWithLogitsLoss tanpa bobot kelas dan tanpa penalti Grad-CAM.
- Presisi: FP32 penuh (AMP dimatikan).
- Early stopping: patience=10 memantau `val_loss` (strict `<`); simpan bobot val-loss terbaik.
- Resumable: menyimpan checkpoint `last.pt` tiap epoch dan `best.pt` saat val_loss membaik.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.seed import set_global_seed
from src.train.checkpoint import load_checkpoint, save_checkpoint
from src.train.early_stopping import EarlyStopping


@dataclass
class TrainConfig:
    """Konfigurasi pelatihan terkunci dari `configs/config.yaml`."""

    lr: float = 1e-4
    weight_decay: float = 1e-4
    batch_size: int = 32
    max_epochs: int = 50
    early_stopping_patience: int = 10
    decision_threshold: float = 0.5
    deterministic: bool = True
    precision: str = "fp32"

    @classmethod
    def from_yaml_cfg(cls, cfg: Dict[str, Any]) -> "TrainConfig":
        tr = cfg["locked"]["train"]
        md = cfg["locked"]["model"]
        assert str(tr["optimizer"]["value"]).lower() == "adamw", "Proposal mengunci optimizer=adamw!"
        assert str(tr["lr_scheduler"]["value"]).lower() == "none", "Proposal melarang lr_scheduler!"
        assert str(tr["loss"]["value"]).lower() == "bce_unweighted", "Proposal mengunci loss=bce_unweighted!"
        assert bool(tr["cam_penalty"]["value"]) is False, "Proposal melarang cam_penalty!"
        return cls(
            lr=float(tr["lr"]["value"]),
            weight_decay=float(tr["weight_decay"]["value"]),
            batch_size=int(tr["batch_size"]["value"]),
            max_epochs=int(tr["max_epochs"]["value"]),
            early_stopping_patience=int(tr["early_stopping_patience"]["value"]),
            decision_threshold=float(md["decision_threshold"]["value"]),
            deterministic=bool(tr["deterministic"]["value"]),
            precision=str(tr["precision"]["value"]),
        )


def check_qc_gate_before_training(
    qc_report_path: Path,
    acknowledge_qc_fail: bool = False,
) -> Dict[str, Any]:
    """Pastikan gerbang QC RSUA (L4) lulus atau telah diakui sadar via `ACKNOWLEDGE_QC_FAIL`."""
    qc_report_path = Path(qc_report_path)
    if not qc_report_path.exists():
        raise FileNotFoundError(
            f"Laporan QC belum ditemukan di {qc_report_path}. Jalankan Notebook 02 terlebih dahulu!"
        )
    report = json.loads(qc_report_path.read_text(encoding="utf-8"))
    rsua_status = str(report.get("rsua_qc", {}).get("status", "UNKNOWN")).upper()
    if rsua_status == "FAIL" and not acknowledge_qc_fail:
        raise RuntimeError(
            "QC segmentasi paru RSUA berstatus FAIL! Sesuai aturan proposal (L4), "
            "set `ACKNOWLEDGE_QC_FAIL: true` secara sadar di `configs/config.yaml` bila tetap ingin melatih."
        )
    return {"rsua_status": rsua_status, "acknowledged": bool(acknowledge_qc_fail)}


def build_optimizer_and_criterion(
    model: nn.Module,
    train_cfg: TrainConfig,
) -> Tuple[torch.optim.Optimizer, nn.Module, None]:
    """Bangun AdamW (tanpa LR scheduler) & BCEWithLogitsLoss murni sesuai Proposal §3.4."""
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.lr),
        weight_decay=float(train_cfg.weight_decay),
    )
    criterion = nn.BCEWithLogitsLoss()
    lr_scheduler = None  # Tegas terkunci: laju belajar tetap tanpa scheduler
    return optimizer, criterion, lr_scheduler


@torch.no_grad()
def evaluate_model_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
    require_test_split: bool = False,
) -> Tuple[float, pd.DataFrame]:
    """Jalankan inferensi eval pada loader (val/test) dan kembalikan `(mean_loss, predictions_df)`."""
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    total_n = 0
    rows: List[Dict[str, Any]] = []

    for batch in loader:
        if require_test_split:
            splits = set(str(s).lower() for s in batch["split"])
            if splits != {"test"}:
                raise AssertionError(
                    f"Pelanggaran Aturan Panah Merah: evaluasi tahap 5 hanya boleh memakai split='test', ditemukan {splits}!"
                )

        x = batch["x"].to(device, dtype=torch.float32)
        y = batch["y"].to(device, dtype=torch.float32)
        logits = model(x).squeeze(-1)
        loss = criterion(logits, y)

        bsz = int(y.shape[0])
        total_loss += float(loss.item()) * bsz
        total_n += bsz

        logits_np = logits.detach().cpu().numpy()
        probs_np = torch.sigmoid(logits).detach().cpu().numpy()
        y_np = y.detach().cpu().numpy().astype(int)
        preds_np = (probs_np >= float(threshold)).astype(int)

        for i in range(bsz):
            rows.append({
                "image_id": str(batch["image_id"][i]),
                "patient_id": str(batch["patient_id"][i]),
                "group_id": str(batch["group_id"][i]),
                "source": str(batch["source"][i]),
                "view_position": str(batch["view_position"][i]),
                "split": str(batch["split"][i]),
                "r_paru_224": float(batch["r_paru_224"][i]),
                "label_id": int(y_np[i]),
                "logit": float(logits_np[i]),
                "prob": float(probs_np[i]),
                "pred": int(preds_np[i]),
            })

    mean_loss = total_loss / max(1, total_n)
    return float(mean_loss), pd.DataFrame(rows)


def train_single_run(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    scheme: str,
    seed: int,
    train_cfg: TrainConfig,
    checkpoints_dir: Path,
    logs_dir: Path,
    device: torch.device,
    resume: bool = True,
    show_progress: bool = True,
) -> Dict[str, Any]:
    """Latih satu kombinasi `(scheme, seed)` secara deterministik FP32 & resumable."""
    set_global_seed(int(seed), deterministic=train_cfg.deterministic)

    checkpoints_dir = Path(checkpoints_dir)
    logs_dir = Path(logs_dir)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    run_tag = f"{scheme}_seed{seed}"
    best_ckpt = checkpoints_dir / f"{run_tag}_best.pt"
    last_ckpt = checkpoints_dir / f"{run_tag}_last.pt"
    hist_csv = logs_dir / f"train_history_{run_tag}.csv"
    summary_json = logs_dir / f"run_summary_{run_tag}.json"

    # Skip otomatis bila run sudah selesai penuh sebelumnya (resumable)
    if resume and best_ckpt.exists() and summary_json.exists():
        existing_summary = json.loads(summary_json.read_text(encoding="utf-8"))
        if existing_summary.get("status") == "COMPLETED":
            return existing_summary

    model = model.to(device)
    optimizer, criterion, lr_scheduler = build_optimizer_and_criterion(model, train_cfg)
    assert lr_scheduler is None, "Scheduler harus None sesuai Proposal Bab III §3.4!"

    early_stopper = EarlyStopping(patience=train_cfg.early_stopping_patience, min_delta=0.0)
    history: List[Dict[str, Any]] = []
    start_epoch = 1

    # Pulihkan progres bila runtime Colab sempat terputus di tengah epoch
    if resume and last_ckpt.exists():
        ckpt = load_checkpoint(last_ckpt, model=model, optimizer=optimizer, map_location=device)
        start_epoch = int(ckpt["epoch"]) + 1
        history = list(ckpt.get("history", []))
        if ckpt.get("early_stopping_state") is not None:
            early_stopper.load_state_dict(ckpt["early_stopping_state"])

        # Geser seed RNG & DataLoader secara deterministik saat resume agar epoch lanjutan
        # tidak mengulang urutan batch & augmentasi acak dari epoch awal yang sudah dilalui.
        if start_epoch > 1:
            from src.data.dataset import _make_worker_init_fn

            resume_seed = int(seed) + 10007 * int(start_epoch)
            set_global_seed(resume_seed, deterministic=train_cfg.deterministic)
            if getattr(train_loader, "generator", None) is not None:
                train_loader.generator.manual_seed(resume_seed)
            if getattr(train_loader, "worker_init_fn", None) is not None:
                train_loader.worker_init_fn = _make_worker_init_fn(resume_seed)

    t_run_start = time.perf_counter()
    has_nan_loss = any(
        (not math.isfinite(float(r["train_loss"]))) or (not math.isfinite(float(r["val_loss"])))
        for r in history
    )

    epoch_range = range(start_epoch, int(train_cfg.max_epochs) + 1)
    if show_progress:
        epoch_range = tqdm(epoch_range, desc=f"Train {run_tag}", leave=True)

    for epoch in epoch_range:
        if early_stopper.should_stop:
            break

        t_ep = time.perf_counter()
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0

        for batch in train_loader:
            x = batch["x"].to(device, dtype=torch.float32)
            y = batch["y"].to(device, dtype=torch.float32)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x).squeeze(-1)
            loss = criterion(logits, y)
            if not torch.isfinite(loss):
                has_nan_loss = True
            loss.backward()
            optimizer.step()

            bsz = int(y.shape[0])
            tr_loss_sum += float(loss.item()) * bsz
            tr_n += bsz

        train_loss = tr_loss_sum / max(1, tr_n)
        val_loss, val_pred_df = evaluate_model_predictions(
            model, val_loader, device=device, threshold=train_cfg.decision_threshold, require_test_split=False
        )
        if not math.isfinite(train_loss) or not math.isfinite(val_loss):
            has_nan_loss = True

        y_val_true = val_pred_df["label_id"].to_numpy()
        y_val_prob = val_pred_df["prob"].to_numpy()
        val_auc = (
            float(roc_auc_score(y_val_true, y_val_prob))
            if len(np.unique(y_val_true)) == 2
            else float("nan")
        )
        val_acc = float((val_pred_df["pred"].to_numpy() == y_val_true).mean())

        ep_sec = time.perf_counter() - t_ep
        is_best = early_stopper.step(val_loss, epoch=epoch)

        rec = {
            "scheme": scheme,
            "seed": int(seed),
            "epoch": int(epoch),
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "val_auc": float(val_auc),
            "val_acc": float(val_acc),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "is_best": bool(is_best),
            "bad_epochs": int(early_stopper.bad_epochs),
            "epoch_sec": float(ep_sec),
        }
        history.append(rec)
        pd.DataFrame(history).to_csv(hist_csv, index=False, encoding="utf-8")

        extra_meta = {"scheme": scheme, "seed": int(seed), "precision": train_cfg.precision}
        if is_best:
            save_checkpoint(
                best_ckpt,
                model=model,
                optimizer=None,
                epoch=epoch,
                best_val_loss=early_stopper.best_loss,
                best_epoch=early_stopper.best_epoch,
                early_stopping_state=early_stopper.state_dict(),
                history=history,
                extra=extra_meta,
            )
        save_checkpoint(
            last_ckpt,
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            best_val_loss=early_stopper.best_loss,
            best_epoch=early_stopper.best_epoch,
            early_stopping_state=early_stopper.state_dict(),
            history=history,
            extra=extra_meta,
        )

        if early_stopper.should_stop:
            break

    # Pastikan best_ckpt selalu ada bahkan jika semua val_loss NaN
    if not best_ckpt.exists():
        save_checkpoint(
            best_ckpt,
            model=model,
            optimizer=None,
            epoch=len(history),
            best_val_loss=early_stopper.best_loss,
            best_epoch=early_stopper.best_epoch,
            early_stopping_state=early_stopper.state_dict(),
            history=history,
            extra={"scheme": scheme, "seed": int(seed)},
        )

    best_rows = [r for r in history if r["epoch"] == early_stopper.best_epoch]
    best_val_auc = float(best_rows[0]["val_auc"]) if best_rows else float("nan")
    mean_ep_sec = float(np.mean([r["epoch_sec"] for r in history])) if history else 0.0
    total_sec = float(time.perf_counter() - t_run_start)

    summary = {
        "scheme": scheme,
        "seed": int(seed),
        "status": "COMPLETED",
        "epochs_trained": int(len(history)),
        "best_epoch": int(early_stopper.best_epoch),
        "best_val_loss": float(early_stopper.best_loss),
        "best_val_auc": best_val_auc,
        "has_nan_loss": bool(has_nan_loss),
        "early_stopped": bool(early_stopper.should_stop),
        "mean_epoch_sec": mean_ep_sec,
        "total_time_sec": total_sec,
        "best_checkpoint": str(best_ckpt),
        "history_csv": str(hist_csv),
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Hemat ruang Google Drive: hapus checkpoint sementara `last.pt` (~48 MB) bila run sudah selesai
    # dan `best.pt` (~16 MB) sudah aman tersimpan.
    if best_ckpt.exists() and last_ckpt.exists() and len(history) >= int(train_cfg.max_epochs) or (
        best_ckpt.exists() and last_ckpt.exists() and early_stopper.should_stop
    ):
        pass  # dikelola di blok eksplisit di bawah
    if best_ckpt.exists() and last_ckpt.exists() and summary["status"] == "COMPLETED":
        # Pertahankan last.pt hanya jika max_epochs kecil (misal unit test resume), hapus jika early_stopped atau penuh
        if early_stopper.should_stop or int(train_cfg.max_epochs) >= 10:
            try:
                last_ckpt.unlink()
            except OSError:
                pass
    return summary
