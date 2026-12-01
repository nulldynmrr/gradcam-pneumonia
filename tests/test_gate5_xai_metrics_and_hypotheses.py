"""Unit & E2E tests Gerbang 5: Grad-CAM, ACR/IoU-Paru, metrik klasifikasi, statistik, & Hipotesis 1–2."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.evaluation.aggregate import (
    aggregate_localization_by_confusion_group,
    aggregate_localization_to_patient_level,
    aggregate_predictions_to_patient_level,
    evaluate_training_stability,
)
from src.evaluation.classification_metrics import (
    compute_binary_classification_metrics,
    compute_confusion_matrix_df,
    evaluate_predictions_by_strata,
)
from src.evaluation.statistics import (
    evaluate_hypothesis_1,
    evaluate_hypothesis_2,
    holm_bonferroni,
)
from src.models.factory import create_model
from src.seed import set_global_seed
from src.viz.eval_plots import export_latex_table, plot_gradcam_overlay_comparison
from src.xai.gradcam import GradCAM
from src.xai.localization_metrics import (
    assign_confusion_group,
    compute_acr,
    compute_acr_norm,
    compute_iou_paru,
    compute_localization_metrics_for_sample,
)


def test_gradcam_target_sign_layer_configurable_and_batch_equals_single() -> None:
    set_global_seed(42, deterministic=True)
    model = create_model("fusion_4ch", pretrained=False)
    model.eval()
    x = torch.randn(3, 4, 224, 224)

    # Batch vs single-sample Grad-CAM harus identik pada mode eval()
    with GradCAM(model, target_layer_name="conv_head") as gc_batch:
        res_batch = gc_batch.generate(x)

    assert res_batch["heatmaps"].shape == (3, 224, 224)
    assert float(res_batch["heatmaps"].min()) >= 0.0
    assert float(res_batch["heatmaps"].max()) <= 1.0 + 1e-6

    for i in range(3):
        with GradCAM(model, target_layer_name="conv_head") as gc_one:
            res_one = gc_one.generate(x[i : i + 1])
        assert np.allclose(res_batch["heatmaps"][i], res_one["heatmaps"][0], atol=1e-4)
        expected_sign = 1.0 if res_one["probs"][0] >= 0.5 else -1.0
        assert res_one["target_signs"][0] == pytest.approx(expected_sign)

    # Cek target_sign eksplisit (+z vs -z) menghasilkan peta berbeda
    with GradCAM(model, target_layer_name="conv_head") as gc_sign:
        hm_pos = gc_sign.generate(x[:1], target_sign=torch.tensor([1.0]))["heatmaps"][0]
        hm_neg = gc_sign.generate(x[:1], target_sign=torch.tensor([-1.0]))["heatmaps"][0]
    assert not np.allclose(hm_pos, hm_neg)

    # Layer configurable (AMBIG-5: bn2 juga bisa dipakai)
    with GradCAM(model, target_layer_name="bn2") as gc_bn2:
        res_bn2 = gc_bn2.generate(x[:1])
    assert res_bn2["heatmaps"].shape == (1, 224, 224)


def test_acr_bounds_uniform_eq_rparu_zero_map_and_iou_top30() -> None:
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:70, 20:70] = 1  # r_paru = 0.25
    r_paru = float(mask.mean())
    assert r_paru == pytest.approx(0.25)

    # Heatmap seragam positif -> ACR == r_paru & ACR_norm == 1.0
    uniform_h = np.ones((100, 100), dtype=np.float32)
    acr_u = compute_acr(uniform_h, mask, eps=1e-6)
    assert acr_u == pytest.approx(r_paru, abs=1e-5)
    assert compute_acr_norm(acr_u, r_paru) == pytest.approx(1.0, abs=1e-4)

    # Heatmap seluruhnya di dalam paru -> ACR ~ 1.0
    inside_h = mask.astype(np.float32)
    assert compute_acr(inside_h, mask) > 0.999
    assert compute_iou_paru(inside_h, mask, top_fraction=0.30) == pytest.approx(1.0)

    # Zero heatmap (AMBIG-6) -> ACR == 0.0 & IoU == 0.0 (tanpa NaN)
    zero_h = np.zeros((100, 100), dtype=np.float32)
    m_zero = compute_localization_metrics_for_sample(zero_h, mask)
    assert m_zero["acr"] == 0.0
    assert m_zero["iou_paru"] == 0.0
    assert assign_confusion_group(1, 1) == "TP"
    assert assign_confusion_group(0, 0) == "TN"
    assert assign_confusion_group(0, 1) == "FP"
    assert assign_confusion_group(1, 0) == "FN"


def test_classification_metrics_known_case_and_red_arrow_guard() -> None:
    y_true = np.array([1, 1, 1, 0, 0, 0])
    y_prob = np.array([0.9, 0.8, 0.4, 0.7, 0.2, 0.1])  # TP=2, FN=1, FP=1, TN=2
    m = compute_binary_classification_metrics(y_true, y_prob, threshold=0.5)
    assert m["tp"] == 2 and m["fn"] == 1 and m["fp"] == 1 and m["tn"] == 2
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["specificity"] == pytest.approx(2 / 3)
    assert m["balanced_accuracy"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)

    cm_df = compute_confusion_matrix_df(y_true, (y_prob >= 0.5).astype(int))
    assert int(cm_df.iloc[0]["pred_Normal"]) == 2
    assert int(cm_df.iloc[1]["pred_Pneumonia"]) == 2

    # Pelanggaran Panah Merah: val tidak boleh masuk tahap 5
    bad_df = pd.DataFrame({
        "split": ["val"] * 6,
        "source": ["rsna"] * 6,
        "view_position": ["AP"] * 6,
        "label_id": y_true,
        "prob": y_prob,
    })
    with pytest.raises(AssertionError, match="Panah Merah"):
        evaluate_predictions_by_strata(bad_df, enforce_test_only=True)


def test_holm_bonferroni_and_h1_h2_pass_and_fail_verdicts(tmp_path: Path) -> None:
    adj = holm_bonferroni([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06])

    rng = np.random.default_rng(123)
    n_pat = 120
    labels = np.array([0] * (n_pat // 2) + [1] * (n_pat // 2))
    gids = [f"pat_{i:03d}" for i in range(n_pat)]

    # Skenario PASS H1 & PASS H2: fusion_4ch setara/lebih baik dari baseline & jelas unggul dari hardmask
    p_base = np.where(labels == 1, rng.uniform(0.55, 0.95, n_pat), rng.uniform(0.05, 0.45, n_pat))
    p_fus = np.clip(p_base + np.where(labels == 1, 0.03, -0.03), 0.01, 0.99)
    p_hard = np.where(labels == 1, rng.uniform(0.35, 0.85, n_pat), rng.uniform(0.15, 0.65, n_pat))

    preds_pass = {
        "baseline_3ch": pd.DataFrame({"group_id": gids, "label_id": labels, "prob": p_base}),
        "fusion_4ch": pd.DataFrame({"group_id": gids, "label_id": labels, "prob": p_fus}),
        "hardmask_3ch": pd.DataFrame({"group_id": gids, "label_id": labels, "prob": p_hard}),
    }
    h1_pass = evaluate_hypothesis_1(preds_pass, B=300, alpha=0.05, noninf_margin=-0.010, seed=42)
    assert h1_pass["verdict"] == "DITERIMA"

    # Skenario FAIL H1: fusion_4ch identik buruk dengan hardmask
    preds_fail = {
        "baseline_3ch": preds_pass["baseline_3ch"],
        "fusion_4ch": preds_pass["hardmask_3ch"].copy(),
        "hardmask_3ch": preds_pass["hardmask_3ch"],
    }
    h1_fail = evaluate_hypothesis_1(preds_fail, B=200, alpha=0.05, noninf_margin=-0.010, seed=42)
    assert h1_fail["verdict"] == "DITOLAK"

    # Skenario PASS H2 & FAIL H2
    acr_base = rng.uniform(0.45, 0.60, n_pat)
    iou_base = rng.uniform(0.30, 0.42, n_pat)
    loc_pass = {
        "baseline_3ch": pd.DataFrame({"group_id": gids, "label_id": labels, "acr": acr_base, "acr_norm": acr_base / 0.25, "iou_paru": iou_base}),
        "fusion_4ch": pd.DataFrame({"group_id": gids, "label_id": labels, "acr": acr_base + 0.08, "acr_norm": (acr_base + 0.08) / 0.25, "iou_paru": iou_base + 0.06}),
        "hardmask_3ch": pd.DataFrame({"group_id": gids, "label_id": labels, "acr": acr_base + 0.12, "acr_norm": (acr_base + 0.12) / 0.25, "iou_paru": iou_base + 0.08}),
    }
    h2_pass = evaluate_hypothesis_2(loc_pass, B=300, alpha=0.05, delta_acr_min=0.020, delta_iou_min=0.010, seed=42)
    assert h2_pass["verdict"] == "DITERIMA"

    loc_fail = {
        "baseline_3ch": loc_pass["baseline_3ch"],
        "fusion_4ch": loc_pass["baseline_3ch"].copy(),
        "hardmask_3ch": loc_pass["hardmask_3ch"],
    }
    h2_fail = evaluate_hypothesis_2(loc_fail, B=200, alpha=0.05, delta_acr_min=0.020, delta_iou_min=0.010, seed=42)
    assert h2_fail["verdict"] == "DITOLAK"

    # Cek ekspor LaTeX murni Python & overlay plot
    tex_path = export_latex_table(h1_pass["details_df"][["comparison", "metric", "diff_obs", "passed"]], "Uji H1", "tab:h1", tmp_path / "h1.tex")
    assert tex_path.exists() and "\\begin{tabular}" in tex_path.read_text(encoding="utf-8")

    dummy_img = np.full((64, 64), 0.5, dtype=np.float32)
    dummy_mask = np.zeros((64, 64), dtype=np.uint8)
    dummy_mask[16:48, 16:48] = 1
    ov_path = tmp_path / "overlay.png"
    plot_gradcam_overlay_comparison(
        [{
            "title": "TP | rsna | sample1",
            "image_224": dummy_img,
            "mask_224": dummy_mask,
            "heatmaps": {s: dummy_mask.astype(np.float32) for s in ("baseline_3ch", "hardmask_3ch", "fusion_4ch")},
            "metrics": {s: {"acr": 0.9, "iou_paru": 0.7} for s in ("baseline_3ch", "hardmask_3ch", "fusion_4ch")},
        }],
        save_path=ov_path,
        show=False,
    )
    assert ov_path.exists() and ov_path.stat().st_size > 1000


def test_patient_aggregation_stability_and_confusion_group_min_n() -> None:
    # Uji agregasi multi-image patient + multi-seed
    rows = []
    for scheme in ("baseline_3ch", "fusion_4ch"):
        for seed in (42, 100, 2024, 2025, 2026):
            for img_i in range(2):
                rows.append({
                    "scheme": scheme, "seed": seed, "split": "test",
                    "image_id": f"img_{img_i}", "patient_id": "p1", "group_id": "kermany_p1",
                    "source": "kermany", "view_position": "FRONTAL", "label_id": 1,
                    "logit": 1.0, "prob": 0.8 if img_i == 0 else 0.6,
                    "acr": 0.7, "acr_norm": 2.8, "iou_paru": 0.5, "r_paru_224": 0.25,
                    "conf_group": "TP",
                })
    df = pd.DataFrame(rows)
    pat_p = aggregate_predictions_to_patient_level(df)
    assert len(pat_p) == 2
    assert pat_p.iloc[0]["prob"] == pytest.approx(0.7)

    pat_l = aggregate_localization_to_patient_level(df)
    assert len(pat_l) == 2
    assert pat_l.iloc[0]["acr"] == pytest.approx(0.7)

    grp_df = aggregate_localization_by_confusion_group(df, min_n_per_seed=5)
    assert bool(grp_df.iloc[0]["all_seeds_meet_min_n"]) is False  # hanya 2 citra/seed < 5

    runs_df = pd.DataFrame([
        {"scheme": "fusion_4ch", "seed": s, "status": "COMPLETED", "has_nan_loss": False, "best_epoch": 12, "best_val_loss": 0.2}
        for s in (42, 100, 2024, 2025, 2026)
    ])
    test_seed_df = pd.DataFrame([
        {"scheme": "fusion_4ch", "seed": s, "stratum": "overall", "auc_roc": 0.94 + i * 0.001, "f1": 0.89}
        for i, s in enumerate((42, 100, 2024, 2025, 2026))
    ])
    stab = evaluate_training_stability(runs_df, test_seed_df, sigma_auc_max=0.010, expected_n_seeds=5)
    assert stab.iloc[0]["stability_verdict"] == "STABIL"
