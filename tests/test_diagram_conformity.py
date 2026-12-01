"""Test konformitas arsitektur & daftar modul/notebook terhadap `configs/pipeline_stages.yaml`."""

from __future__ import annotations

import yaml

from src.paths import get_repo_root


def test_all_pipeline_stages_modules_and_notebooks_exist() -> None:
    repo = get_repo_root()
    stages_cfg = yaml.safe_load((repo / "configs" / "pipeline_stages.yaml").read_text(encoding="utf-8"))

    registered_nbs = set(stages_cfg.get("infrastructure_notebooks", []))
    for stage in stages_cfg["stages"]:
        for box in stage["boxes"]:
            for nb_stem in box["notebooks"]:
                registered_nbs.add(nb_stem)
                nb_path = repo / "notebooks" / f"{nb_stem}.ipynb"
                assert nb_path.exists(), f"Notebook terdaftar hilang di disk: {nb_path}"
            for mod_rel in box["modules"]:
                mod_path = repo / mod_rel
                assert mod_path.exists(), f"Modul terdaftar hilang di disk: {mod_path}"

    for nb_stem in stages_cfg.get("infrastructure_notebooks", []):
        nb_path = repo / "notebooks" / f"{nb_stem}.ipynb"
        assert nb_path.exists(), f"Infrastructure notebook hilang di disk: {nb_path}"

    # Pastikan tidak ada notebook liar yang belum terdaftar di pipeline_stages.yaml
    actual_nbs = {p.stem for p in (repo / "notebooks").glob("*.ipynb")}
    unregistered = actual_nbs - registered_nbs
    assert not unregistered, f"Ditemukan notebook tidak terdaftar di pipeline_stages.yaml: {unregistered}"
