"""SMILES BPE 토큰 거리, 원인 회귀 분석, 다양성 탐욕 선정기 단위 테스트."""

from pathlib import Path
import sys
import numpy as np
import pytest

V2_ROOT = Path(__file__).resolve().parents[1]
if str(V2_ROOT) not in sys.path:
    sys.path.insert(0, str(V2_ROOT))

from auditcell_v2.smiles_audit import (  # noqa: E402
    analyze_bpe_distance_root_cause,
    compute_token_distance_metrics,
    levenshtein_distance,
    multiset_jaccard_distance,
    normalized_levenshtein,
    select_diverse_drugs_greedy,
)


def test_levenshtein_and_multiset_jaccard():
    assert levenshtein_distance("", "") == 0
    assert levenshtein_distance("abc", "") == 3
    assert levenshtein_distance([10, 20, 30], [10, 99, 30]) == 1
    assert normalized_levenshtein([1, 2, 3, 4], [1, 2, 3, 4]) == 0.0
    assert normalized_levenshtein([], []) == 0.0
    assert normalized_levenshtein("kitten", "sitting") == pytest.approx(3.0 / 7.0)

    # 중복 빈도 차이를 멀티셋 Jaccard가 정확히 감지해야 함
    assert multiset_jaccard_distance([1, 1, 2], [1, 2, 2]) == pytest.approx(0.5)
    assert multiset_jaccard_distance([1, 2], [2, 1]) == 0.0
    assert multiset_jaccard_distance([], []) == 0.0


def test_compute_token_distance_metrics():
    m_same = compute_token_distance_metrics("c1ccccc1", "c1ccccc1", [10, 20, 30], [10, 20, 30])
    assert m_same["exact_string_match"] == 1.0
    assert m_same["bpe_norm_lev"] == 0.0
    assert m_same["bpe_multiset_jaccard"] == 0.0

    m_diff = compute_token_distance_metrics("c1ccccc1", "C1=CC=CC=C1", [10, 20, 30], [11, 21, 31, 41, 51])
    assert m_diff["exact_string_match"] == 0.0
    assert m_diff["bpe_lev"] == 5.0
    assert m_diff["bpe_norm_lev"] == 1.0
    assert m_diff["tok_len_delta_ratio"] == pytest.approx(2.0 / 5.0)


def test_analyze_bpe_distance_root_cause():
    records = []
    # 정확한 동일 문자열(exact_string_match=1) 5건 + 단조 증가 관계 12건
    for _ in range(5):
        records.append({
            "exact_string_match": 1.0,
            "bpe_norm_lev": 0.0,
            "bpe_multiset_jaccard": 0.0,
            "char_norm_lev": 0.0,
            "tok_len_delta_ratio": 0.0,
            "collapse_1_minus_r_res": 0.0,
            "sign_flip_pct": 0.0,
        })
    for i in range(1, 13):
        d = i * 0.07
        records.append({
            "exact_string_match": 0.0,
            "bpe_norm_lev": d,
            "bpe_multiset_jaccard": d * 0.9,
            "char_norm_lev": d * 0.8,
            "tok_len_delta_ratio": 0.1,  # 상수 특성 테스트
            "collapse_1_minus_r_res": 0.05 + 0.85 * d,
            "sign_flip_pct": 2.0 + 40.0 * d,
        })

    out = analyze_bpe_distance_root_cause(records, exclude_exact_matches=True)
    main = out["bpe_norm_lev__vs__collapse_1_minus_r_res"]
    assert main["n"] == 12.0
    assert main["spearman_rho"] == pytest.approx(1.0)
    assert main["ols_r2"] == pytest.approx(1.0)

    const_case = out["tok_len_delta_ratio__vs__collapse_1_minus_r_res"]
    assert const_case["spearman_rho"] == 0.0
    assert const_case["spearman_p"] == 1.0

    # 표본 부족(n < 3) 안전 처리
    small = analyze_bpe_distance_root_cause(records[-2:], exclude_exact_matches=True)
    assert np.isnan(small["bpe_norm_lev__vs__collapse_1_minus_r_res"]["spearman_rho"])


def test_select_diverse_drugs_greedy_determinism_and_spread():
    cands = [
        {"drug": "Simvastatin", "aromatic_frac": 0.0, "n_heavy_atoms": 30, "n_chiral_centers": 7, "n_rings": 3, "smiles_len": 80},
        {"drug": "DrugA_NearSimva", "aromatic_frac": 0.01, "n_heavy_atoms": 31, "n_chiral_centers": 7, "n_rings": 3, "smiles_len": 81},
        {"drug": "DrugB_Aromatic", "aromatic_frac": 0.9, "n_heavy_atoms": 15, "n_chiral_centers": 0, "n_rings": 2, "smiles_len": 25},
        {"drug": "DrugC_Large", "aromatic_frac": 0.5, "n_heavy_atoms": 60, "n_chiral_centers": 2, "n_rings": 6, "smiles_len": 140},
    ]
    sel = select_diverse_drugs_greedy(cands, required_names=["Simvastatin"], n_total=3)
    names = [s["drug"] for s in sel]
    assert names[0] == "Simvastatin"
    assert len(names) == 3
    # Simvastatin과 거의 동일한 DrugA_NearSimva는 후순위로 밀려야 함
    assert "DrugA_NearSimva" not in names
    assert select_diverse_drugs_greedy(cands, required_names=["Simvastatin"], n_total=3) == sel
    assert select_diverse_drugs_greedy(cands, required_names=[], n_total=0) == []


def test_analyze_bpe_root_cause_excludes_stereochem_ablation_and_none():
    records = [
        {"variant_group": "exact_isomer", "exact_string_match": 0.0, "bpe_norm_lev": 0.1, "collapse_1_minus_r_res": 0.1, "sign_flip_pct": 1.0},
        {"variant_group": "exact_isomer", "exact_string_match": 0.0, "bpe_norm_lev": 0.5, "collapse_1_minus_r_res": 0.5, "sign_flip_pct": 5.0},
        {"variant_group": "exact_isomer", "exact_string_match": 0.0, "bpe_norm_lev": 0.9, "collapse_1_minus_r_res": 0.9, "sign_flip_pct": 9.0},
        # None 포함 행은 예외 없이 스킵돼야 함
        {"variant_group": "exact_isomer", "exact_string_match": 0.0, "bpe_norm_lev": None, "collapse_1_minus_r_res": 0.4, "sign_flip_pct": 4.0},
        # stereochem_ablation(NoStereo)에 의도적 역방향 노이즈 주입 -> exact_isomer 필터 시 완전 배제돼야 함
        {"variant_group": "stereochem_ablation", "exact_string_match": 0.0, "bpe_norm_lev": 0.95, "collapse_1_minus_r_res": 0.01, "sign_flip_pct": 0.0},
    ]
    out = analyze_bpe_distance_root_cause(
        records,
        distance_cols=("bpe_norm_lev",),
        target_cols=("collapse_1_minus_r_res",),
        exclude_exact_matches=True,
        allowed_variant_groups=("exact_isomer",),
    )
    res = out["bpe_norm_lev__vs__collapse_1_minus_r_res"]
    assert res["n"] == 3.0
    assert res["spearman_rho"] == pytest.approx(1.0)
