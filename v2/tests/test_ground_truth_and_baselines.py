"""Tahoe-100M / K562 습식 정답 정렬 및 5대 단순 기준선 스코어카드 단위 테스트."""

from pathlib import Path
import sys
import numpy as np
import pytest

V2_ROOT = Path(__file__).resolve().parents[1]
if str(V2_ROOT) not in sys.path:
    sys.path.insert(0, str(V2_ROOT))

from auditcell_v2.ground_truth import (  # noqa: E402
    align_prediction_and_truth,
    build_cell_line_alias_map,
    compare_five_baselines,
    evaluate_prediction_vs_truth,
    normalize_concentration_str,
    resolve_cell_line_gt_entry,
    resolve_column_map,
    select_drug_concentration,
    summarize_baseline_comparison,
)


def test_resolve_column_map_aliases_and_missing():
    cols = ["gene_name", "drug", "Cell_ID_DepMap", "padj", "log2FoldChange", "baseMean"]
    cmap = resolve_column_map(cols, required=("gene_name", "log2FoldChange", "drug"))
    assert cmap["gene_name"] == "gene_name"
    assert cmap["cell_line"] == "Cell_ID_DepMap"

    alt_cols = ["symbol", "compound", "depmap_id", "fdr", "lfc"]
    cmap2 = resolve_column_map(alt_cols, required=("gene_name", "log2FoldChange", "drug"))
    assert cmap2["gene_name"] == "symbol"
    assert cmap2["log2FoldChange"] == "lfc"
    assert cmap2["padj"] == "fdr"

    with pytest.raises(KeyError):
        resolve_column_map(["only_one_col"], required=("gene_name", "log2FoldChange"))


def test_align_and_scale_invariant_evaluation():
    genes = [f"G{i}" for i in range(60)]
    rng = np.random.default_rng(123)
    truth_vals = rng.normal(0.0, 1.0, size=60)
    truth_map = {g.lower(): float(v) for g, v in zip(genes, truth_vals)}
    padj_map = {g: (0.001 if i < 20 else 0.5) for i, g in enumerate(genes)}

    pred_ln = truth_vals * np.log(2.0) + rng.normal(0.0, 0.1, size=60)
    pred_log2 = pred_ln / np.log(2.0)

    common, p1, t1, q1 = align_prediction_and_truth(genes, pred_ln, truth_map, padj_map)
    _, p2, t2, q2 = align_prediction_and_truth(genes, pred_log2, truth_map, padj_map)
    assert len(common) == 60

    m1 = evaluate_prediction_vs_truth(p1, t1, q1, top_ks=(20, 50))
    m2 = evaluate_prediction_vs_truth(p2, t2, q2, top_ks=(20, 50))
    # ln vs log2 배율 불변성 검증
    for key in ("all_pearson_r", "all_spearman_rho", "all_cosine", "all_dir_acc_pct", "all_zscore_rmse", "top20_signed_jaccard"):
        assert m1[key] == pytest.approx(m2[key], abs=1e-6)
    assert m1["sig_n"] == 20.0


def test_compare_five_baselines_vehicle_calibration_advantage():
    """차량(DMSO) 편향이 강할 때 VehicleCal이 Raw와 MeanDeltaGlobal을 압도하는지 검증합니다."""
    n = 80
    genes = [f"GENE{i}" for i in range(n)]
    rng = np.random.default_rng(7)
    true_bio = rng.normal(0.0, 1.0, size=n)
    mean_delta = rng.normal(0.0, 1.5, size=n)  # 생물학 신호와 무관한 강한 사전 편향
    dmso_raw = mean_delta * 1.8  # Null non-inversion 드리프트 모사
    pred_raw = dmso_raw + true_bio * 0.6
    pred_res = pred_raw - mean_delta

    truth_map = {g: float(v) for g, v in zip(genes, true_bio)}
    sc = compare_five_baselines(genes, truth_map, mean_delta, pred_raw, pred_res, dmso_raw, top_ks=(30,))

    assert sc["Zero_Change"]["all_pearson_r"] == 0.0
    assert sc["Zero_Change"]["all_dir_acc_pct"] == 0.0
    assert sc["CellGemma_VehicleCal"]["top30_pearson_r"] > 0.99
    assert sc["CellGemma_VehicleCal"]["top30_pearson_r"] > sc["CellGemma_Raw"]["top30_pearson_r"]
    assert sc["CellGemma_VehicleCal"]["top30_pearson_r"] > sc["Mean_Delta_Global"]["top30_pearson_r"]

    # 8개 약물 스코어카드 집계 테스트
    summary = summarize_baseline_comparison([sc] * 8, "CellGemma_VehicleCal", "Mean_Delta_Global", "top30_pearson_r")
    assert summary["n_drugs"] == 8.0
    assert summary["win_rate_pct"] == 100.0
    assert summary["wilcoxon_p"] < 0.02
    assert summarize_baseline_comparison([], "CellGemma_VehicleCal", "Mean_Delta_Global")["n_drugs"] == 0.0


def test_concentration_normalization_selection_and_cell_line_bridge():
    assert normalize_concentration_str(5) == "5.0 uM"
    assert normalize_concentration_str("5uM") == "5.0 uM"
    assert normalize_concentration_str("500 nM") == "0.5 uM"
    assert normalize_concentration_str("0.05 µM") == "0.05 uM"
    assert normalize_concentration_str(None) is None
    assert normalize_concentration_str(np.nan) is None

    # V1 우선 농도가 실측 목록에 있으면 빈도와 무관하게 우선 채택
    c_pref, matched = select_drug_concentration(["0.05", "0.05", "5.0"], preferred_conc="5.0 uM")
    assert c_pref == "5.0 uM" and matched is True

    # 우선 농도가 없으면 최빈값(동률 시 최고 농도) 결정론적 선정
    c_tie, matched2 = select_drug_concentration(["0.05", "5.0"], preferred_conc="1.0 uM")
    assert c_tie == "5.0 uM" and matched2 is True

    c_fb, matched3 = select_drug_concentration([], preferred_conc=None, fallback="5.0 uM")
    assert c_fb == "5.0 uM" and matched3 is False

    # cell_line_metadata 별칭 브리지(A549 / CVCL -> ACH-000681)
    alias_map = build_cell_line_alias_map([
        {"Cell_ID_DepMap": "ACH-000681", "cell_name": "A549", "Cell_ID_Cellosaur": "CVCL_0023"},
    ])
    cl_gt = {"ACH-000681": {"lfc": {"B2M": -0.3}}}
    mk, entry = resolve_cell_line_gt_entry("A549", cl_gt, alias_map=alias_map)
    assert mk == "ACH-000681" and entry["lfc"]["B2M"] == -0.3
    mk2, entry2 = resolve_cell_line_gt_entry("cvcl_0023", cl_gt, alias_map=alias_map)
    assert mk2 == "ACH-000681" and entry2 is not None
    assert resolve_cell_line_gt_entry("UNKNOWN_LINE", cl_gt, alias_map=alias_map) == (None, None)


def test_align_and_summarize_handle_none_values_cleanly():
    common, p, t, q = align_prediction_and_truth(
        ["G1", "G2", "G3"],
        np.array([0.2, -0.3, 0.5]),
        {"G1": 0.4, "G2": None, "G3": -0.1},
        {"G1": 0.01, "G2": 0.02, "G3": None},
    )
    assert common == ["G1", "G3"]
    assert len(p) == 2 and q[1] == 1.0

    sc_with_none = [
        {"CellGemma_VehicleCal": {"top50_pearson_r": None}, "Mean_Delta_Global": {"top50_pearson_r": 0.1}},
        {"CellGemma_VehicleCal": {"top50_pearson_r": 0.5}, "Mean_Delta_Global": {"top50_pearson_r": 0.1}},
        {"CellGemma_VehicleCal": {"top50_pearson_r": 0.6}, "Mean_Delta_Global": {"top50_pearson_r": 0.2}},
    ]
    res = summarize_baseline_comparison(sc_with_none, "CellGemma_VehicleCal", "Mean_Delta_Global", "top50_pearson_r")
    assert res["n_drugs"] == 2.0
    assert res["win_rate_pct"] == 100.0
