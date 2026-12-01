"""Adaptasi manual lapisan konvolusi pertama (stem conv) EfficientNet-B0 menjadi 4-channel.

Mengacu pada Proposal Bab III §3.3 Persamaan (3.2) dan SPEC_FROM_PROPOSAL (M2):
- DILARANG menggunakan `timm.create_model(..., in_chans=4)` karena rumus inisialisasi timm
  berbeda dari Persamaan (3.2) proposal.
- Bobot 3 channel pertama (c in {0, 1, 2}) disalin persis dari bobot pralatih ImageNet RGB.
- Bobot channel ke-4 (c = 3) diinisialisasi tepat sebagai rata-rata bobot 3 channel RGB:
  W_f[:, 3, :, :] = (1/3) * sum_{j=0}^{2} W_ImageNet[:, j, :, :].
"""

from __future__ import annotations

import torch
import torch.nn as nn


def adapt_stem_to_4ch(model: nn.Module) -> nn.Module:
    """Ubah `model.conv_stem` EfficientNet-B0 dari 3 channel menjadi 4 channel sesuai Pers. (3.2)."""
    if not hasattr(model, "conv_stem") or not isinstance(model.conv_stem, nn.Conv2d):
        raise AttributeError("Model tidak memiliki atribut `conv_stem` bertipe nn.Conv2d.")

    old_conv: nn.Conv2d = model.conv_stem
    if old_conv.in_channels != 3:
        raise ValueError(
            f"Adaptasi Pers. (3.2) mewajibkan stem awal 3-channel, ditemukan in_channels={old_conv.in_channels}."
        )

    new_conv = nn.Conv2d(
        in_channels=4,
        out_channels=old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        dilation=old_conv.dilation,
        groups=old_conv.groups,
        bias=(old_conv.bias is not None),
        padding_mode=old_conv.padding_mode,
    )

    with torch.no_grad():
        w_rgb = old_conv.weight.detach().clone()  # (32, 3, 3, 3)
        w_ch4 = w_rgb.mean(dim=1, keepdim=True)   # (32, 1, 3, 3)
        new_conv.weight.copy_(torch.cat([w_rgb, w_ch4], dim=1))
        if old_conv.bias is not None and new_conv.bias is not None:
            new_conv.bias.copy_(old_conv.bias.detach().clone())

    # Verifikasi kontrak Persamaan (3.2) secara eksplisit
    assert tuple(new_conv.weight.shape) == (old_conv.out_channels, 4, *old_conv.kernel_size)
    assert torch.allclose(new_conv.weight[:, :3], old_conv.weight, atol=1e-7)
    assert torch.allclose(new_conv.weight[:, 3], old_conv.weight.mean(dim=1), atol=1e-7)

    model.conv_stem = new_conv
    return model


def verify_stem_4ch_weights(model: nn.Module, reference_3ch_weight: torch.Tensor) -> bool:
    """Pastikan bobot stem 4-channel sesuai Persamaan (3.2) terhadap bobot ImageNet 3-channel."""
    w = model.conv_stem.weight.detach().cpu()
    ref = reference_3ch_weight.detach().cpu()
    if tuple(w.shape) != (ref.shape[0], 4, ref.shape[2], ref.shape[3]):
        return False
    rgb_ok = torch.allclose(w[:, :3], ref, atol=1e-6)
    ch4_ok = torch.allclose(w[:, 3], ref.mean(dim=1), atol=1e-6)
    return bool(rgb_ok and ch4_ok)
