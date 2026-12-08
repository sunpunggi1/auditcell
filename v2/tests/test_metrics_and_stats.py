"""지표 계산 및 대응표본 비모수 통계(Wilcoxon, Bootstrap CI, BH-FDR, 층화) 단위 테스트."""

import json
from pathlib import Path
import sys
import numpy as np
import pytest

V2_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = V2_ROOT.parent
if str(V2_ROOT) not in sys.path:
    sys.path.insert(0, str(V2_ROOT))

from auditcell_v2.config import PATHWAY_MODULES  # noqa: E402
from auditcell_v2.metrics import (  # noqa: E402
    compute_pathway_scores,
    cosine_sim,
    direction_accuracy_pct,
    jaccard_signed,
    pearson_r,
    residual_pearson_r,
    sign_flip_rate,
    spearman_rho,
    top_k_signed_jaccard_from_vectors,
    zscore_rmse,
)
from auditcell_v2.stats import (  # noqa: E402
    benjamini_hochberg,
    paired_wilcoxon_bootstrap,
    run_hypothesis_battery,
    run_stratified_paired_analysis,
)


def test_core_metrics_and_edge_cases():
    a = np.array([1.0, 2.0, 3.0, 4.0])
    assert abs(pearson_r(a, 2.0 * a + 5.0) - 1.0) < 1e-12
    assert abs(pearson_r(a, -a) - (-1.0)) < 1e-12
    assert pearson_r(np.ones(4), a) == 0.0
    assert spearman_rho(a, a ** 3) == pytest.approx(1.0)
    assert cosine_sim(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == 0.0
    assert cosine_sim(np.zeros(3), np.ones(3)) == 0.0

    with pytest.raises(ValueError):
        pearson_r(np.array([1.0, np.nan]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        pearson_r(np.array([1.0, 2.0]), np.array([1.0]))

    assert jaccard_signed(["A", "B"], ["C"], ["a", "B"], ["c"], k=10) == 1.0
    assert jaccard_signed([], [], [], [], k=10) == 1.0
    assert sign_flip_rate(["A", "B"], ["C"], ["C"], ["A", "B"]) == 100.0
    assert sign_flip_rate(["A"], [], ["B"], []) == 0.0


def test_scale_invariance_and_direction_accuracy():
    truth = np.array([2.0, -1.5, 0.8, -0.3, 0.0])
    pred = np.array([1.0, -0.75, 0.4, -0.15, 0.0])
    assert direction_accuracy_pct(pred, truth) == 100.0
    assert direction_accuracy_pct(np.zeros_like(truth), truth) == 0.0
    assert direction_accuracy_pct(-pred, truth) == 0.0

    # ln vs log2 배율 불변성 검증
    scaled = pred * np.log(2.0)
    assert zscore_rmse(pred, truth) == pytest.approx(zscore_rmse(scaled, truth), abs=1e-12)
    assert top_k_signed_jaccard_from_vectors(pred, truth, k=4) == 1.0
    assert top_k_signed_jaccard_from_vectors(-pred, truth, k=4) == 0.0


def test_compute_pathway_scores():
    genes = ["B2M", "HLA-B", "MT-CO1", "MT-CO3", "GAPDH"]
    lfc = np.array([-0.2, -0.1, -0.4, -0.2, -0.5])
    sc = compute_pathway_scores(lfc, genes, PATHWAY_MODULES, watch_genes=("B2M", "GAPDH", "MISSING"))
    assert sc["B2M"] == pytest.approx(-0.2)
    assert sc["Mito_OXPHOS"] == pytest.approx(-0.3)
    assert np.isnan(sc["MISSING"])


def test_paired_wilcoxon_matches_v1_verified_results_exactly():
    """V1 auditcell_verified_results.json n=10 수치와 100% 일치하는지 교차검증합니다."""
    v1_path = REPO_ROOT / "data" / "auditcell_verified_results.json"
    d = json.loads(v1_path.read_text(encoding="utf-8"))
    p3 = d["phase3b_n10"]

    res_b2m = paired_wilcoxon_bootstrap(p3["Simva_5.0"]["B2M"], p3["Simva_0.5"]["B2M"], n_boot=10000, seed=2026)
    assert res_b2m.n == 10
    assert res_b2m.n_neg == 10 and res_b2m.n_pos == 0
    assert abs(res_b2m.delta_mean - (-0.1229)) < 1e-3
    assert abs(res_b2m.wilcoxon_p - 0.001953125) < 1e-6

    res_zero = paired_wilcoxon_bootstrap(p3["Cele_5.0"]["B2M"], p3["DMSO_0.05"]["B2M"])
    assert res_zero.wilcoxon_p == 1.0
    assert res_zero.cohens_dz == 0.0
    assert res_zero.n_zero == 10

    with pytest.raises(ValueError):
        paired_wilcoxon_bootstrap([1.0], [2.0])
    with pytest.raises(ValueError):
        paired_wilcoxon_bootstrap([1.0, np.nan], [1.0, 2.0])


def test_benjamini_hochberg_and_stratified_analysis():
    fdr = benjamini_hochberg([0.001, 0.04, 0.03, 0.5])
    assert len(fdr) == 4
    assert fdr[0] == pytest.approx(0.004)
    assert fdr[2] <= fdr[1] <= fdr[3] <= 1.0
    assert benjamini_hochberg([]) == []
    with pytest.raises(ValueError):
        benjamini_hochberg([-0.1, 0.5])

    # 층화 분석 테스트 (CellLine_A: n=5, CellLine_B: n=2 -> B는 min_group_n=3으로 제외)
    recs = []
    for i in range(5):
        recs.append({"cell_idx": i, "cell_line": "A549", "cond": "Simva_5.0", "B2M": -0.2 - 0.01 * i})
        recs.append({"cell_idx": i, "cell_line": "A549", "cond": "Simva_0.5", "B2M": 0.05})
    for i in range(5, 7):
        recs.append({"cell_idx": i, "cell_line": "RARE", "cond": "Simva_5.0", "B2M": -0.1})
        recs.append({"cell_idx": i, "cell_line": "RARE", "cond": "Simva_0.5", "B2M": 0.05})

    strata = run_stratified_paired_analysis(recs, "cell_line", "Simva_5.0", "Simva_0.5", "B2M", min_group_n=3)
    assert len(strata) == 1
    assert strata[0]["stratum"] == "A549"
    assert strata[0]["n"] == 5

    batt = run_hypothesis_battery(recs, [("Simva_5.0", "Simva_0.5", "B2M", "Cliff")])
    assert len(batt) == 1
    assert batt[0]["n"] == 7
    assert batt[0]["n_neg"] == 7


def test_residual_pearson_r_zero_vectors_and_none_in_stats():
    z = np.zeros(10, dtype=np.float64)
    v = np.linspace(-1.0, 1.0, 10)
    assert residual_pearson_r(z, z) == 1.0
    assert residual_pearson_r(z, v) == 0.0
    assert residual_pearson_r(v, v) == pytest.approx(1.0)

    recs_with_none = [
        {"cell_idx": 0, "cell_line": "A549", "cond": "A", "B2M": None},
        {"cell_idx": 0, "cell_line": "A549", "cond": "B", "B2M": 0.1},
        {"cell_idx": 1, "cell_line": "A549", "cond": "A", "B2M": -0.2},
        {"cell_idx": 1, "cell_line": "A549", "cond": "B", "B2M": 0.1},
    ]
    with pytest.raises(ValueError):
        run_hypothesis_battery(recs_with_none, [("A", "B", "B2M", "Test")])
    # 층화 분석은 유효 쌍만 남기고 min_group_n 미만이면 안전 제외
    assert run_stratified_paired_analysis(recs_with_none, "cell_line", "A", "B", "B2M", min_group_n=2) == []
