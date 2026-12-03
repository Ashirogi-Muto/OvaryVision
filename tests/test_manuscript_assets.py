import os
from pathlib import Path
import pytest

def test_manuscript_assets_exist():
    root = Path(__file__).resolve().parent.parent
    manuscript_dir = root / "manuscript"
    macros_file = manuscript_dir / "data_macros.tex"
    primary_tab = manuscript_dir / "tables/tab_primary_endpoints.tex"
    tumour_tab = manuscript_dir / "tables/tab_tumour_metrics.tex"
    normal_tab = manuscript_dir / "tables/tab_normal_ovary_metrics.tex"
    class_tab = manuscript_dir / "tables/tab_classification_benchmark.tex"
    synth_tab = manuscript_dir / "tables/tab_synthetic_integrity.tex"
    training_tab = manuscript_dir / "tables/tab_training_summary.tex"

    assert macros_file.is_file(), "data_macros.tex should exist"
    assert primary_tab.is_file(), "tab_primary_endpoints.tex should exist"
    assert tumour_tab.is_file(), "tab_tumour_metrics.tex should exist"
    assert normal_tab.is_file(), "tab_normal_ovary_metrics.tex should exist"
    assert class_tab.is_file(), "tab_classification_benchmark.tex should exist"
    assert synth_tab.is_file(), "tab_synthetic_integrity.tex should exist"
    assert training_tab.is_file(), "tab_training_summary.tex should exist"

def test_data_macros_consistency():
    root = Path(__file__).resolve().parent.parent
    macros_file = root / "manuscript/data_macros.tex"
    content = macros_file.read_text(encoding="utf-8")

    # Verify critical expected macro definitions from empirical tables
    assert r"\newcommand{\TotalScans}{1{,}469}" in content
    assert r"\newcommand{\HeldoutTestScans}{469}" in content
    assert r"\newcommand{\TestTumourScans}{382}" in content
    assert r"\newcommand{\TestNormalScans}{87}" in content
    assert r"\newcommand{\ValidOverlapScans}{193}" in content
    assert r"\newcommand{\DeltaLprCBObs}{-0.0710}" in content
    assert r"\newcommand{\DeltaLprCBBonfP}{0.0078}" in content
    assert r"\newcommand{\DeltaDscCBBonfP}{1.0}" in content

def test_compiled_pdf_exists():
    root = Path(__file__).resolve().parent.parent
    pdf_file = root / "manuscript/main.pdf"
    assert pdf_file.is_file(), "Compiled main.pdf should exist"
    assert pdf_file.stat().st_size > 500_000, "Compiled main.pdf should be non-trivial (>500KB)"
