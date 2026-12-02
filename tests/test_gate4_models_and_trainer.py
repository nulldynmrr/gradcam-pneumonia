"""Unit & integration tests Gerbang 4: EfficientNet-B0 4-ch Pers. (3.2), Dataset, EarlyStopping, & Trainer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import timm
import torch
import torch.nn as nn

from src.data.dataset import CXRCacheDataset, make_dataloader, stage_processed_cache_to_local
from src.models.factory import create_model
from src.models.fusion4ch import adapt_stem_to_4ch, verify_stem_4ch_weights
from src.seed import set_global_seed
from src.train.early_stopping import EarlyStopping
from src.train.trainer import TrainConfig, build_optimizer_and_criterion, train_single_run


def _make_tiny_processed_cache(root: Path, n_per_split: int = 8) -> tuple[Path, pd.DataFrame]:
    proc = root / "processed"
    (proc / "images_224").mkdir(parents=True, exist_ok=True)
    (proc / "masks_224").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    rows = []
    idx = 0
    for split in ("train", "val", "test"):
        for k in range(n_per_split):
            lbl = k % 2
            img = np.full((224, 224), 0.25 if lbl == 0 else 0.70, dtype=np.float32)
            img += rng.normal(0.0, 0.05, size=(224, 224)).astype(np.float32)
            img = np.clip(img, 0.0, 1.0)
            mask = np.zeros((224, 224), dtype=np.uint8)
            mask[40:180, 35:95] = 1
            mask[40:180, 125:185] = 1
            img_id = f"{split}_{idx:03d}"
            np.save(proc / "images_224" / f"{img_id}.npy", img)
            np.save(proc / "masks_224" / f"{img_id}.npy", mask)
            rows.append({
                "image_id": img_id,
                "source": "kermany" if (k % 4 < 2) else "rsna",
                "split": split,
                "label": "Pneumonia" if lbl == 1 else "Normal",
                "label_id": lbl,
                "patient_id": f"p_{split}_{k}",
                "group_id": f"{'kermany' if (k % 4 < 2) else 'rsna'}_p_{split}_{k}",
                "view_position": "AP" if k % 2 == 0 else "PA",
                "r_paru_224": float(mask.mean()),
                "image_224_path": f"images_224/{img_id}.npy",
                "mask_224_path": f"masks_224/{img_id}.npy",
            })
            idx += 1
    meta_df = pd.DataFrame(rows)
    meta_df.to_csv(proc / "lung_mask_metadata.csv", index=False)
    return proc, meta_df


def test_head_shape_single_logit_and_full_finetuning() -> None:
    for scheme, expected_c in (("baseline_3ch", 3), ("hardmask_3ch", 3), ("fusion_4ch", 4)):
        model = create_model(scheme=scheme, pretrained=False, dropout=0.2, num_classes=1)
        assert model.conv_stem.in_channels == expected_c
        assert all(p.requires_grad for p in model.parameters())
        x = torch.randn(2, expected_c, 224, 224)
        out = model(x)
        assert tuple(out.shape) == (2, 1)


def test_stem_4ch_matches_eq32_and_differs_from_timm_in_chans4() -> None:
    set_global_seed(42, deterministic=True)
    m_3ch = timm.create_model("efficientnet_b0", pretrained=False, num_classes=1, in_chans=3)
    w_ref = m_3ch.conv_stem.weight.detach().clone()

    m_4ch = adapt_stem_to_4ch(m_3ch)
    assert verify_stem_4ch_weights(m_4ch, w_ref) is True
    assert tuple(m_4ch.conv_stem.weight.shape) == (32, 4, 3, 3)
    assert torch.allclose(m_4ch.conv_stem.weight[:, :3], w_ref, atol=1e-7)
    assert torch.allclose(m_4ch.conv_stem.weight[:, 3], w_ref.mean(dim=1), atol=1e-7)

    # timm in_chans=4 menginisialisasi acak/skala berbeda dari Pers. (3.2)
    set_global_seed(42, deterministic=True)
    m_timm4 = timm.create_model("efficientnet_b0", pretrained=False, num_classes=1, in_chans=4)
    assert not torch.allclose(m_timm4.conv_stem.weight[:, 3], m_timm4.conv_stem.weight[:, :3].mean(dim=1), atol=1e-5)


def test_trainer_no_scheduler_and_bce_unweighted() -> None:
    model = create_model("fusion_4ch", pretrained=False)
    cfg = TrainConfig(lr=1e-4, weight_decay=1e-4)
    opt, crit, sched = build_optimizer_and_criterion(model, cfg)
    assert isinstance(opt, torch.optim.AdamW)
    assert isinstance(crit, nn.BCEWithLogitsLoss)
    assert crit.pos_weight is None
    assert sched is None
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-4)
    assert opt.param_groups[0]["weight_decay"] == pytest.approx(1e-4)


def test_early_stopping_strict_lt_and_state_roundtrip() -> None:
    es = EarlyStopping(patience=2, min_delta=0.0)
    assert es.step(0.50, epoch=1) is True
    assert es.best_epoch == 1
    # Nilai sama persis (strict <) TIDAK dianggap perbaikan (AMBIG-18)
    assert es.step(0.50, epoch=2) is False
    assert es.should_stop is False
    state = es.state_dict()
    es2 = EarlyStopping(patience=2)
    es2.load_state_dict(state)
    assert es2.step(0.55, epoch=3) is False
    assert es2.should_stop is True
    assert es2.best_epoch == 1


def test_dataset_red_arrow_forbids_val_test_augmentation_and_staging(tmp_path: Path) -> None:
    proc, meta_df = _make_tiny_processed_cache(tmp_path, n_per_split=4)

    with pytest.raises(AssertionError, match="Panah Merah"):
        CXRCacheDataset(meta_df, proc, scheme="fusion_4ch", split="val", augment=True)
    with pytest.raises(AssertionError, match="Panah Merah"):
        CXRCacheDataset(meta_df, proc, scheme="fusion_4ch", split="test", augment=True)

    staged = stage_processed_cache_to_local(proc, tmp_path / "local_ssd", meta_df=meta_df, num_workers=2, show_progress=False)
    assert (staged / "lung_mask_metadata.csv").exists()
    ds = CXRCacheDataset(meta_df, staged, scheme="fusion_4ch", split="test", augment=False, return_raw_pair=True)
    item = ds[0]
    assert tuple(item["x"].shape) == (4, 224, 224)
    assert set(torch.unique(item["x"][3]).tolist()).issubset({0.0, 1.0})


def test_resume_training_and_cpu_determinism(tmp_path: Path) -> None:
    proc, meta_df = _make_tiny_processed_cache(tmp_path, n_per_split=6)
    tr_ds = CXRCacheDataset(meta_df, proc, scheme="fusion_4ch", split="train", augment=False)
    va_ds = CXRCacheDataset(meta_df, proc, scheme="fusion_4ch", split="val", augment=False)

    # Jalankan 1 epoch -> lalu resume ke 2 epoch
    ckpt_dir = tmp_path / "ckpts"
    logs_dir = tmp_path / "logs"

    set_global_seed(42, deterministic=True)
    m1 = create_model("fusion_4ch", pretrained=False)
    s1 = train_single_run(
        model=m1,
        train_loader=make_dataloader(tr_ds, batch_size=3, shuffle=True, num_workers=0, seed=42),
        val_loader=make_dataloader(va_ds, batch_size=3, shuffle=False, num_workers=0, seed=42),
        scheme="fusion_4ch",
        seed=42,
        train_cfg=TrainConfig(max_epochs=1, early_stopping_patience=5, batch_size=3),
        checkpoints_dir=ckpt_dir,
        logs_dir=logs_dir,
        device=torch.device("cpu"),
        resume=False,
        show_progress=False,
    )
    assert s1["epochs_trained"] == 1
    assert s1["has_nan_loss"] is False
    assert (ckpt_dir / "fusion_4ch_seed42_best.pt").exists()

    # Hapus summary agar simulasi resume dari last.pt berjalan ke epoch 2
    (logs_dir / "run_summary_fusion_4ch_seed42.json").unlink()
    m_res = create_model("fusion_4ch", pretrained=False)
    res_loader = make_dataloader(tr_ds, batch_size=3, shuffle=True, num_workers=0, seed=42)
    initial_gen_seed = res_loader.generator.initial_seed()
    s2 = train_single_run(
        model=m_res,
        train_loader=res_loader,
        val_loader=make_dataloader(va_ds, batch_size=3, shuffle=False, num_workers=0, seed=42),
        scheme="fusion_4ch",
        seed=42,
        train_cfg=TrainConfig(max_epochs=2, early_stopping_patience=5, batch_size=3),
        checkpoints_dir=ckpt_dir,
        logs_dir=logs_dir,
        device=torch.device("cpu"),
        resume=True,
        show_progress=False,
    )
    assert s2["epochs_trained"] == 2
    assert s2["status"] == "COMPLETED"
    # Saat resume (start_epoch=2), generator seed wajib bergeser dari seed awal (42)
    assert res_loader.generator.initial_seed() == 42 + 10007 * 2
    assert res_loader.generator.initial_seed() != initial_gen_seed
