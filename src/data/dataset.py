"""Modul Dataset & DataLoader PyTorch berbasis cache `data/processed/` (I_224 & M_224).

Mengacu pada Proposal Bab III (§3.2.2, §3.3, §3.4) & aturan panah merah (`pipeline_stages.yaml`):
- Membaca citra `I_224` (float32 [0,1]) dan mask biner `M_224` (uint8 {0,1}) dari cache satu kali.
- Augmentasi berpasangan (`PairwiseAffineTransform`) HANYA boleh aktif pada `split == 'train'`.
- `val` dan `test` WAJIB `augment=False` (deterministik; memicu AssertionError bila dilanggar).
- Menyediakan helper `stage_processed_cache_to_local()` untuk menyalin cache secara paralel
  ke SSD lokal Colab (`/content/work/processed`) agar pelatihan 15 model bebas bottleneck FUSE.
"""

from __future__ import annotations

import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from src.data.input_schemes import get_input_tensor
from src.data.transforms import PairwiseAffineTransform


class CXRCacheDataset(Dataset):
    """Dataset PyTorch deterministik dari cache `I_224` & `M_224` untuk 3 konfigurasi masukan."""

    def __init__(
        self,
        meta_df: pd.DataFrame,
        processed_dir: Path,
        scheme: str,
        split: str,
        augment: bool = False,
        transform: Optional[PairwiseAffineTransform] = None,
        return_raw_pair: bool = False,
    ) -> None:
        split_norm = split.strip().lower()
        if split_norm not in {"train", "val", "test"}:
            raise ValueError(f"Split tidak valid: {split!r}. Gunakan 'train', 'val', atau 'test'.")

        # Aturan Panah Merah (pipeline_stages.yaml): val & test DILARANG memakai augmentasi
        if split_norm in {"val", "test"} and augment:
            raise AssertionError(
                f"Pelanggaran Aturan Panah Merah: split='{split_norm}' DILARANG menggunakan augment=True!"
            )

        self.split = split_norm
        self.scheme = scheme.strip().lower()
        self.processed_dir = Path(processed_dir)
        self.augment = bool(augment)
        self.transform = transform if (self.augment and transform is not None) else (
            PairwiseAffineTransform() if self.augment else None
        )
        self.return_raw_pair = bool(return_raw_pair)

        sub = meta_df[meta_df["split"].astype(str).str.lower() == split_norm].reset_index(drop=True)
        if sub.empty:
            raise ValueError(f"Tidak ada sampel untuk split='{split_norm}' pada meta_df.")
        self.df = sub

        # Pra-ekstrak daftar ringan untuk menghindari overhead pandas .iloc di __getitem__
        self._image_ids = self.df["image_id"].astype(str).tolist()
        self._img_paths = [self.processed_dir / str(p) for p in self.df["image_224_path"]]
        self._mask_paths = [self.processed_dir / str(p) for p in self.df["mask_224_path"]]
        self._labels = self.df["label_id"].astype(np.float32).tolist()
        self._patient_ids = self.df["patient_id"].astype(str).tolist()
        self._group_ids = (
            self.df["group_id"].astype(str).tolist()
            if "group_id" in self.df.columns
            else self._patient_ids
        )
        self._sources = (
            self.df["source"].astype(str).tolist()
            if "source" in self.df.columns
            else ["kermany"] * len(self.df)
        )
        self._views = (
            self.df["view_position"].astype(str).tolist()
            if "view_position" in self.df.columns
            else ["UNKNOWN"] * len(self.df)
        )
        self._r_paru = (
            self.df["r_paru_224"].astype(np.float32).tolist()
            if "r_paru_224" in self.df.columns
            else [float("nan")] * len(self.df)
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        i224 = np.load(self._img_paths[idx]).astype(np.float32)
        m224 = np.load(self._mask_paths[idx]).astype(np.uint8)

        if self.augment and self.transform is not None:
            i224, m224 = self.transform(i224, m224)

        x = get_input_tensor(self.scheme, i224, m224)
        sample: Dict[str, Any] = {
            "x": x,
            "y": torch.tensor(self._labels[idx], dtype=torch.float32),
            "image_id": self._image_ids[idx],
            "patient_id": self._patient_ids[idx],
            "group_id": self._group_ids[idx],
            "source": self._sources[idx],
            "view_position": self._views[idx],
            "r_paru_224": float(self._r_paru[idx]),
            "split": self.split,
        }
        if self.return_raw_pair:
            sample["image_224"] = torch.from_numpy(i224.copy())
            sample["mask_224"] = torch.from_numpy(m224.copy())
        return sample


def _make_worker_init_fn(base_seed: int) -> Callable[[int], None]:
    import random

    def _init_worker(worker_id: int) -> None:
        worker_seed = (base_seed + worker_id) % (2**32)
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    return _init_worker


def make_dataloader(
    dataset: CXRCacheDataset,
    batch_size: int = 32,
    shuffle: bool = False,
    num_workers: int = 2,
    seed: int = 42,
    pin_memory: bool = False,
) -> DataLoader:
    """Bangun DataLoader dengan generator & worker_init_fn deterministik terkontrol oleh `seed`."""
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        num_workers=int(num_workers),
        pin_memory=bool(pin_memory),
        worker_init_fn=_make_worker_init_fn(int(seed)) if num_workers > 0 else None,
        generator=gen,
        persistent_workers=bool(num_workers > 0),
    )


def stage_processed_cache_to_local(
    src_processed_dir: Path,
    dst_local_dir: Path,
    meta_df: Optional[pd.DataFrame] = None,
    num_workers: int = 6,
    show_progress: bool = True,
    max_retries: int = 3,
) -> Path:
    """Salin cache `I_224`, `M_224`, dan `lung_mask_metadata.csv` ke SSD lokal secara aman & resumable.

    Menggunakan konkurensi moderat (`num_workers=6`) + retry otomatis agar tidak memicu
    throttling/disconnect Google Drive FUSE saat menyalin ribuan berkas kecil di Colab.
    """
    import time

    src_dir = Path(src_processed_dir)
    dst_dir = Path(dst_local_dir)
    (dst_dir / "images_224").mkdir(parents=True, exist_ok=True)
    (dst_dir / "masks_224").mkdir(parents=True, exist_ok=True)

    src_meta = src_dir / "lung_mask_metadata.csv"
    dst_meta = dst_dir / "lung_mask_metadata.csv"
    if src_meta.exists() and not dst_meta.exists():
        shutil.copyfile(src_meta, dst_meta)

    if meta_df is None:
        if not src_meta.exists():
            raise FileNotFoundError(f"Metadata cache tidak ditemukan: {src_meta}")
        meta_df = pd.read_csv(src_meta)

    rel_files = []
    for col in ("image_224_path", "mask_224_path"):
        for rel in meta_df[col].astype(str):
            if not (dst_dir / rel).exists():
                rel_files.append(rel)

    if not rel_files:
        return dst_dir

    def _copy_one(rel_path: str) -> None:
        dst_p = dst_dir / rel_path
        if dst_p.exists():
            return
        src_p = src_dir / rel_path
        last_err: Optional[Exception] = None
        for attempt in range(max(1, int(max_retries))):
            try:
                shutil.copyfile(src_p, dst_p)
                return
            except OSError as exc:
                last_err = exc
                time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"Gagal menyalin {src_p} setelah {max_retries} percobaan: {last_err}")

    with ThreadPoolExecutor(max_workers=max(1, int(num_workers))) as pool:
        it = pool.map(_copy_one, rel_files)
        if show_progress:
            it = tqdm(it, total=len(rel_files), desc=f"Menyalin cache ke SSD lokal ({dst_dir})")
        for _ in it:
            pass

    return dst_dir
