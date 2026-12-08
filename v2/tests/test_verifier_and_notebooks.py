"""V1 불변성, V2 노트북 AST/부트스트랩 동기화, Fail-Closed 검증기 종단 테스트."""

import json
from pathlib import Path
import sys

V2_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = V2_ROOT.parent
if str(V2_ROOT) not in sys.path:
    sys.path.insert(0, str(V2_ROOT))

from auditcell_v2.checkpoint import (  # noqa: E402
    AtomicJSONLCheckpointer,
    atomic_write_json,
    write_sha256_manifest,
)
from auditcell_v2.config import (  # noqa: E402
    PINNED_COMMIT_SHA,
    REPURPOSING_CONDITIONS_6,
    REPURPOSING_HYPOTHESIS_TESTS,
    SMILES_VARIANT_NAMES,
)
from auditcell_v2.stats import run_hypothesis_battery  # noqa: E402
from auditcell_v2.verifier import (  # noqa: E402
    verify_v1_untouched,
    verify_v2_code_and_notebooks,
    verify_v2_full_results,
    verify_v2_manifest,
)


def test_v1_sha256_untouched_and_v2_code_notebooks_pass():
    v1_ok, v1_msg = verify_v1_untouched(REPO_ROOT)
    assert v1_ok, v1_msg

    v2_ok, v2_errs = verify_v2_code_and_notebooks(V2_ROOT)
    assert v2_ok, f"V2 코드/노트북 검증 실패: {v2_errs}"


def test_notebook_embedded_bootstrap_executes_cleanly(tmp_path: Path, monkeypatch):
    """생성된 노트북의 부트스트랩 셀을 임시 디렉터리에서 실제 실행해 모듈 복원 무결성을 검증합니다."""
    nb_path = V2_ROOT / "notebooks" / "v2_nb0_build_manifest_and_ground_truth.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    bootstrap_code = "".join(nb["cells"][1]["source"])

    monkeypatch.chdir(tmp_path)
    ns = {}
    exec(bootstrap_code, ns)  # noqa: S102
    pkg_dir = ns["PKG_DIR"]
    assert (pkg_dir / "config.py").is_file()
    assert (pkg_dir / "verifier.py").is_file()
    assert ns["ac2"].PINNED_COMMIT_SHA == PINNED_COMMIT_SHA


def test_manifest_and_full_results_verifier_end_to_end(tmp_path: Path):
    """합성 NB0-NB4 산출물로 verify_v2_manifest / verify_v2_full_results의 PASS 및 변조 탐지를 검증합니다."""
    # 1. 합성 매니페스트 (30약물 x 7변형, 12 K562 표적)
    drugs = []
    for i in range(30):
        variants = [
            {
                "variant": v,
                "smiles": "CCO",
                "variant_group": "stereochem_ablation" if v == "NoStereo" else "exact_isomer",
                "roundtrip_verified": (v != "NoStereo"),
            }
            for v in SMILES_VARIANT_NAMES
        ]
        drugs.append({"drug": f"Drug_{i:02d}", "variants": variants})

    manifest = {
        "version": "auditcell_v2.0",
        "pinned_commit_sha": PINNED_COMMIT_SHA,
        "drugs": drugs,
        "k562_targets": [{"gene": f"G{i}"} for i in range(12)],
    }
    man_path = tmp_path / "v2_experiment_manifest.json"
    atomic_write_json(man_path, manifest)
    ok_m, errs_m = verify_v2_manifest(man_path)
    assert ok_m, errs_m

    # 매니페스트 변조(커밋 SHA 오류) -> FAIL
    bad_man = dict(manifest, pinned_commit_sha="0000000")
    bad_path = tmp_path / "bad_manifest.json"
    atomic_write_json(bad_path, bad_man)
    ok_bad, errs_bad = verify_v2_manifest(bad_path)
    assert not ok_bad and any("커밋 SHA" in e for e in errs_bad)

    # 2. 합성 NB1 패리티 + NB3 n=50 재창출 JSONL + NB4 verified_results + SHA256SUMS_V2
    atomic_write_json(
        tmp_path / "parity_gate.json",
        {
            "certified_batch_size": 4,
            "gates": [{"batch_size": 4, "passed": True, "mean_r_res": 0.9995}],
        },
    )

    cp = AtomicJSONLCheckpointer(tmp_path / "exp3a_repurposing_n100.jsonl")
    rows = []
    for cidx in range(50):
        for cond_tag, _, _, _ in REPURPOSING_CONDITIONS_6:
            b2m = -0.15 - 0.001 * cidx if cond_tag == "Simva_5.0" else 0.0577
            hlab = -0.12 - 0.001 * cidx if cond_tag == "Simva_5.0" else -0.0161
            imm = -0.04 if cond_tag == "Simva_5.0" else -0.006
            mito = -0.30 if cond_tag == "Simva_5.0" else -0.18
            gapdh = -0.40 if cond_tag == "Niclo_5.0" else -0.12
            lip = -0.05 if cond_tag == "Cele_5.0" else 0.01
            rows.append({
                "run_key": f"EXP3A|{cond_tag}|C{cidx}|greedy",
                "cond": cond_tag,
                "cell_idx": cidx,
                "decode_mode": "greedy",
                "B2M": b2m,
                "HLA-B": hlab,
                "Immune_Vis": imm,
                "Mito_OXPHOS": mito,
                "GAPDH": gapdh,
                "Lipid_Synth": lip,
            })
    cp.append_many(rows)

    stats = run_hypothesis_battery(rows, REPURPOSING_HYPOTHESIS_TESTS)
    atomic_write_json(tmp_path / "auditcell_v2_verified_results.json", {"exp3a_stats": stats})

    write_sha256_manifest(
        tmp_path,
        [
            "v2_experiment_manifest.json",
            "parity_gate.json",
            "exp3a_repurposing_n100.jsonl",
            "auditcell_v2_verified_results.json",
        ],
        tmp_path / "SHA256SUMS_V2.txt",
    )

    # minimal 4-file subset은 strict_complete=True에서는 거부되어야 하고 strict_complete=False에서만 통과
    ok_strict_4, errs_strict_4 = verify_v2_full_results(tmp_path, min_repurposing_cells=50, strict_complete=True)
    assert not ok_strict_4 and any("필수 아티팩트 누락" in e for e in errs_strict_4)

    ok_f, errs_f = verify_v2_full_results(tmp_path, min_repurposing_cells=50, strict_complete=False)
    assert ok_f, errs_f

    # 극소 p-value(1e-18 수준)를 0.0으로 변조해도 상대오차 검증으로 탐지돼야 함!
    tampered_p = [dict(s) for s in stats]
    tampered_p[0]["wilcoxon_p"] = 0.0
    atomic_write_json(tmp_path / "auditcell_v2_verified_results.json", {"exp3a_stats": tampered_p})
    write_sha256_manifest(
        tmp_path,
        [
            "v2_experiment_manifest.json",
            "parity_gate.json",
            "exp3a_repurposing_n100.jsonl",
            "auditcell_v2_verified_results.json",
        ],
        tmp_path / "SHA256SUMS_V2.txt",
    )
    ok_p, errs_p = verify_v2_full_results(tmp_path, min_repurposing_cells=50, strict_complete=False)
    assert not ok_p and any("Wilcoxon p 불일치" in e for e in errs_p)

    # 통계 변조 + 해시 재봉인 시에도 재계산 불일치로 Fail-Closed 탐지돼야 함!
    tampered_stats = [dict(s) for s in stats]
    tampered_stats[0]["delta_mean"] = 0.9999
    atomic_write_json(tmp_path / "auditcell_v2_verified_results.json", {"exp3a_stats": tampered_stats})
    write_sha256_manifest(
        tmp_path,
        [
            "v2_experiment_manifest.json",
            "parity_gate.json",
            "exp3a_repurposing_n100.jsonl",
            "auditcell_v2_verified_results.json",
        ],
        tmp_path / "SHA256SUMS_V2.txt",
    )
    ok_t, errs_t = verify_v2_full_results(tmp_path, min_repurposing_cells=50, strict_complete=False)
    assert not ok_t and any("통계 불일치" in e for e in errs_t)

    # 가짜 UNKNOWN 단일군 층화 포함 시 Fail-Closed 거부
    atomic_write_json(
        tmp_path / "auditcell_v2_verified_results.json",
        {"exp3a_stats": stats, "exp3a_b2m_strata": [{"stratum": "UNKNOWN", "n": 50}]},
    )
    write_sha256_manifest(
        tmp_path,
        [
            "v2_experiment_manifest.json",
            "parity_gate.json",
            "exp3a_repurposing_n100.jsonl",
            "auditcell_v2_verified_results.json",
        ],
        tmp_path / "SHA256SUMS_V2.txt",
    )
    ok_u, errs_u = verify_v2_full_results(tmp_path, min_repurposing_cells=50, strict_complete=False)
    assert not ok_u and any("UNKNOWN" in e for e in errs_u)


def test_nb4_analysis_plotting_and_sealing_end_to_end(tmp_path: Path):
    """NB4의 집계·출판용 그림(4종 PNG+PDF)·SHA256 봉인·최종 검증 셀을 합성 데이터로 직접 실행합니다."""
    import matplotlib
    import pandas as pd

    matplotlib.use("Agg")
    art_dir = tmp_path / "artifacts"
    fig_dir = tmp_path / "figures"
    art_dir.mkdir()
    fig_dir.mkdir()

    # 합성 NB0-NB3 산출물 생성
    drugs = [
        {
            "drug": f"Drug_{i:02d}",
            "variants": [
                {
                    "variant": v,
                    "smiles": "CCO",
                    "variant_group": "stereochem_ablation" if v == "NoStereo" else "exact_isomer",
                    "roundtrip_verified": (v != "NoStereo"),
                }
                for v in SMILES_VARIANT_NAMES
            ],
        }
        for i in range(25)
    ]
    atomic_write_json(
        art_dir / "v2_experiment_manifest.json",
        {
            "version": "auditcell_v2.0",
            "pinned_commit_sha": PINNED_COMMIT_SHA,
            "drugs": drugs,
            "k562_targets": [{"gene": f"G{i}"} for i in range(8)],
        },
    )
    atomic_write_json(
        art_dir / "parity_gate.json",
        {"certified_batch_size": 4, "gates": [{"batch_size": 4, "passed": True}]},
    )
    per_drug_sc = [
        {
            "drug": d["drug"],
            "Zero_Change": {"top50_pearson_r": 0.0},
            "Mean_Delta_Global": {"top50_pearson_r": 0.10 + 0.005 * i},
            "CellGemma_Raw": {"top50_pearson_r": 0.25 + 0.005 * i},
            "CellGemma_Residual": {"top50_pearson_r": 0.30 + 0.005 * i},
            "CellGemma_VehicleCal": {"top50_pearson_r": 0.45 + 0.005 * i},
        }
        for i, d in enumerate(drugs)
    ]
    atomic_write_json(
        art_dir / "exp1_baseline_scorecard.json",
        {
            "win_vehiclecal_vs_mean_delta_top50_r": {"win_rate_pct": 100.0},
            "win_vehiclecal_vs_raw_top50_r": {"win_rate_pct": 100.0},
            "per_drug_pan_cell_line": per_drug_sc,
        },
    )
    exp2_rows = []
    for i, d in enumerate(drugs):
        for v_i, v in enumerate(SMILES_VARIANT_NAMES):
            r_val = 1.0 if v == "Tahoe_Orig" else max(0.1, 0.9 - 0.12 * v_i)
            exp2_rows.append({
                "drug": d["drug"], "cell_idx": 0, "variant": v,
                "r_res": r_val, "collapse_1_minus_r_res": 1.0 - r_val,
                "r_full": r_val, "jac100": r_val, "sign_flip_pct": 5.0 * v_i,
                "gt_top50_r": 0.4 * r_val, "bpe_norm_lev": 0.15 * v_i,
                "exact_string_match": 1.0 if v == "Tahoe_Orig" else 0.0,
            })
    pd.DataFrame(exp2_rows).to_csv(art_dir / "exp2_smiles_summary.csv", index=False)
    atomic_write_json(
        art_dir / "exp2_bpe_root_cause.json",
        {"bpe_norm_lev__vs__collapse_1_minus_r_res": {"spearman_rho": 0.88}},
    )

    cp3a = AtomicJSONLCheckpointer(art_dir / "exp3a_repurposing_n100.jsonl")
    repurp_rows = []
    for cidx in range(50):
        for cond_tag, _, _, _ in REPURPOSING_CONDITIONS_6:
            repurp_rows.append({
                "run_key": f"EXP3A|{cond_tag}|C{cidx}|greedy",
                "cond": cond_tag, "cell_idx": cidx, "cell_line": "A549" if cidx < 25 else "MCF7",
                "decode_mode": "greedy",
                "B2M": -0.15 - 0.001 * cidx if cond_tag == "Simva_5.0" else 0.0577,
                "HLA-B": -0.12 if cond_tag == "Simva_5.0" else -0.0161,
                "Immune_Vis": -0.04 if cond_tag == "Simva_5.0" else -0.005,
                "Mito_OXPHOS": -0.30 if cond_tag == "Simva_5.0" else -0.18,
                "GAPDH": -0.40 if cond_tag == "Niclo_5.0" else -0.12,
                "Lipid_Synth": -0.05 if cond_tag == "Cele_5.0" else 0.01,
            })
    cp3a.append_many(repurp_rows)

    cp3b = AtomicJSONLCheckpointer(art_dir / "exp3b_k562_crispr.jsonl")
    cp3b.append_many([
        {"run_key": "k1", "cond_group": "KG", "l2_vs_md": 1.8},
        {"run_key": "k2", "cond_group": "NoKG", "l2_vs_md": 1.5},
        {"run_key": "k3", "cond_group": "Null", "l2_vs_md": 1.45},
    ])
    cp4 = AtomicJSONLCheckpointer(art_dir / "exp4_quantization_15drugs.jsonl")
    cp4.append_many([
        {"run_key": f"q{i}", "drug": f"Drug_{i:02d}", "r_res_bf16_vs_4bit": 0.85 + 0.01 * i, "sign_flip_pct": 0.0}
        for i in range(6)
    ])

    nb4_path = V2_ROOT / "notebooks" / "v2_nb4_analysis_figures_and_verify.ipynb"
    nb4 = json.loads(nb4_path.read_text(encoding="utf-8"))
    ns = {
        "ARTIFACTS_DIR": art_dir,
        "FIGURES_DIR": fig_dir,
        "OVERRIDE_MIN_REPURPOSING_CELLS": 50,
        "OVERRIDE_STRICT_COMPLETE": False,
    }
    for cell in nb4["cells"][2:]:
        if cell["cell_type"] == "code":
            exec("".join(cell["source"]), ns)  # noqa: S102

    assert (art_dir / "SHA256SUMS_V2.txt").is_file()
    assert (art_dir / "auditcell_v2_verified_results.json").is_file()
    for stem in (
        "fig_v2_1_ground_truth_baselines",
        "fig_v2_2_smiles_30drugs_bpe_rootcause",
        "fig_v2_3_repurposing_n100_stratified",
        "fig_v2_4_crispr_and_quantization",
    ):
        assert (fig_dir / f"{stem}.png").is_file()
        assert (fig_dir / f"{stem}.pdf").is_file()


def test_nb4_fail_closed_rejects_underpowered_cohort_and_verifier_catches_corrupt_aux_jsonl(tmp_path: Path):
    """NB4-3이 n<50 축소 코호트를 통과시키지 않고 Fail-Closed로 거부하는지, 검증기가 보조 JSONL 손상을 탐지하는지 검증합니다."""
    import matplotlib
    import pandas as pd
    import pytest

    matplotlib.use("Agg")
    art_dir = tmp_path / "artifacts"
    fig_dir = tmp_path / "figures"
    art_dir.mkdir()
    fig_dir.mkdir()

    drugs = [
        {
            "drug": f"Drug_{i:02d}",
            "variants": [
                {
                    "variant": v,
                    "smiles": "CCO",
                    "variant_group": "stereochem_ablation" if v == "NoStereo" else "exact_isomer",
                    "roundtrip_verified": (v != "NoStereo"),
                }
                for v in SMILES_VARIANT_NAMES
            ],
        }
        for i in range(25)
    ]
    atomic_write_json(
        art_dir / "v2_experiment_manifest.json",
        {
            "version": "auditcell_v2.0",
            "pinned_commit_sha": PINNED_COMMIT_SHA,
            "drugs": drugs,
            "k562_targets": [{"gene": f"G{i}"} for i in range(8)],
        },
    )
    atomic_write_json(
        art_dir / "parity_gate.json",
        {"certified_batch_size": 4, "gates": [{"batch_size": 4, "passed": True}]},
    )
    atomic_write_json(
        art_dir / "exp1_baseline_scorecard.json",
        {
            "win_vehiclecal_vs_mean_delta_top50_r": {"win_rate_pct": 90.0},
            "win_vehiclecal_vs_raw_top50_r": {"win_rate_pct": 80.0},
            "per_drug_pan_cell_line": [
                {
                    "drug": "Drug_00",
                    "Zero_Change": {"top50_pearson_r": 0.0},
                    "Mean_Delta_Global": {"top50_pearson_r": 0.1},
                    "CellGemma_Raw": {"top50_pearson_r": None},
                    "CellGemma_Residual": {"top50_pearson_r": 0.2},
                    "CellGemma_VehicleCal": {"top50_pearson_r": 0.4},
                }
            ],
        },
    )
    pd.DataFrame([
        {
            "drug": "Drug_00", "cell_idx": 0, "variant": v, "variant_group": "exact_isomer",
            "r_res": 1.0 if v == "Tahoe_Orig" else 0.5, "collapse_1_minus_r_res": 0.0 if v == "Tahoe_Orig" else 0.5,
            "r_full": 0.8, "jac100": 0.6, "sign_flip_pct": 3.0,
            "gt_top50_r": 0.3, "gt_top50_r_vcal": 0.4, "bpe_norm_lev": 0.2,
            "exact_string_match": 1.0 if v == "Tahoe_Orig" else 0.0,
        }
        for v in SMILES_VARIANT_NAMES
    ]).to_csv(art_dir / "exp2_smiles_summary.csv", index=False)
    # Spearman rho가 None인 경우에도 NB4-2 그림이 크래시하지 않아야 함
    atomic_write_json(
        art_dir / "exp2_bpe_root_cause.json",
        {"bpe_norm_lev__vs__collapse_1_minus_r_res": {"spearman_rho": None}},
    )

    # 고의로 n=5 세포만 주입 -> NB4-3은 반드시 AssertionError로 Fail-Closed 실패해야 함!
    cp3a = AtomicJSONLCheckpointer(art_dir / "exp3a_repurposing_n100.jsonl")
    rows_5 = []
    for cidx in range(5):
        for cond_tag, _, _, _ in REPURPOSING_CONDITIONS_6:
            rows_5.append({
                "run_key": f"EXP3A|{cond_tag}|C{cidx}|greedy",
                "cond": cond_tag, "cell_idx": cidx, "cell_line": "A549",
                "decode_mode": "greedy",
                "B2M": -0.2 if cond_tag == "Simva_5.0" else 0.05,
                "HLA-B": -0.1, "Immune_Vis": -0.05, "Mito_OXPHOS": -0.2, "GAPDH": -0.3, "Lipid_Synth": -0.04,
            })
    cp3a.append_many(rows_5)
    AtomicJSONLCheckpointer(art_dir / "exp3b_k562_crispr.jsonl").append_record(
        {"run_key": "k1", "cond_group": "KG", "l2_vs_md": 1.5}
    )
    # exp4에 DMSO 차량 행 + 약물 행 혼재 테스트
    cp4 = AtomicJSONLCheckpointer(art_dir / "exp4_quantization_15drugs.jsonl")
    cp4.append_many([
        {"run_key": "EXP4|DMSO|C4|4bit_greedy", "drug": "DMSO", "cell_idx": 4, "n_gen_tokens_4bit": 10, "text_4bit": ""},
        {"run_key": "EXP4|Drug_00|C4|4bit_greedy", "drug": "Drug_00", "r_res_bf16_vs_4bit": 0.9, "sign_flip_pct": 0.0},
    ])

    nb4_path = V2_ROOT / "notebooks" / "v2_nb4_analysis_figures_and_verify.ipynb"
    nb4 = json.loads(nb4_path.read_text(encoding="utf-8"))
    ns = {"ARTIFACTS_DIR": art_dir, "FIGURES_DIR": fig_dir}
    code_cells = ["".join(c["source"]) for c in nb4["cells"][2:] if c["cell_type"] == "code"]
    # NB4-1 및 NB4-2는 None rho 및 DMSO 행을 안전하게 처리
    exec(code_cells[0], ns)  # noqa: S102
    assert ns["verified_results"]["exp4_quantization_summary"]["n_drugs"] == 1
    exec(code_cells[1], ns)  # noqa: S102
    # NB4-3은 n=5 < 50이므로 반드시 실패해야 함!
    with pytest.raises(AssertionError, match="전체 결과 Fail-Closed 검증 실패"):
        exec(code_cells[2], ns)  # noqa: S102

    # 보조 JSONL(exp2_smiles_audit.jsonl)에 손상 라인 주입 시 verify_v2_full_results가 탐지해야 함
    (art_dir / "exp2_smiles_audit.jsonl").write_text('{"run_key": "ok"}\n{"broken": \n', encoding="utf-8")
    ok_c, errs_c = verify_v2_full_results(art_dir, min_repurposing_cells=5, strict_complete=False)
    assert not ok_c and any("exp2_smiles_audit.jsonl" in e for e in errs_c)


def test_new_audit_metrics_clipped_baseline_drug_level_and_unknown_strata_guard():
    """상수 벡터 NA 분리, 클리핑 기준선, 약물 단위 순열 추론, UNKNOWN 층화 제외를 단위 검증합니다."""
    import numpy as np
    from auditcell_v2.ground_truth import compare_five_baselines
    from auditcell_v2.smiles_audit import analyze_bpe_drug_level
    from auditcell_v2.stats import run_stratified_paired_analysis

    genes = [f"G{i}" for i in range(60)]
    truth = {g: (1.0 if i % 2 == 0 else -1.0) * (60 - i) * 0.05 for i, g in enumerate(genes)}
    md = np.linspace(-0.2, 0.2, 60)
    md_clip = np.maximum(0.0, md)
    raw = md_clip.copy()
    res = np.zeros(60)
    res[0] = 0.5  # Top-50 중 1개만 발화 (정답 부호 + 일치)
    dmso = np.zeros(60)

    sc = compare_five_baselines(genes, truth, md, raw, res, dmso, clipped_mean_delta_vec=md_clip)
    assert "Mean_Delta_Global_Clipped" in sc
    assert sc["Zero_Change"]["top50_is_constant_pred"] is True
    assert sc["Zero_Change"]["top50_pearson_r_strict"] is None
    assert sc["CellGemma_Residual"]["top50_coverage_n"] == 1
    assert sc["CellGemma_Residual"]["top50_emitted_dir_acc_pct"] == 100.0
    assert sc["CellGemma_Residual"]["top50_full_dir_score_pct"] == 2.0

    # 약물 단위 추론 테스트 (n=10 약물 단조 증가)
    rows_exp2 = []
    for di in range(10):
        for vi in range(3):
            rows_exp2.append({
                "drug": f"D{di:02d}",
                "variant_group": "exact_isomer",
                "exact_string_match": 0.0,
                "bpe_norm_lev": 0.1 * (di + 1) + 0.01 * vi,
                "bpe_multiset_jaccard": 0.09 * (di + 1),
                "char_norm_lev": 0.1 * (di + 1),
                "collapse_1_minus_r_res": 0.08 * (di + 1) + 0.005 * vi,
                "sign_flip_pct": 1.0 * di,
            })
    dl = analyze_bpe_drug_level(rows_exp2, n_perm=500, n_boot=500)
    entry = dl["bpe_norm_lev__vs__collapse_1_minus_r_res"]
    assert entry["n_drugs"] == 10
    assert entry["spearman_rho"] > 0.95
    assert entry["perm_p_two_sided"] < 0.01

    # 모두 UNKNOWN인 경우 층화 분석이 빈 리스트를 반환해야 함
    unk_rows = []
    for c in range(10):
        unk_rows.append({"cell_idx": c, "cond": "A", "cell_line": "UNKNOWN", "B2M": -0.2})
        unk_rows.append({"cell_idx": c, "cond": "B", "cell_line": "UNKNOWN", "B2M": 0.05})
    assert run_stratified_paired_analysis(unk_rows, "cell_line", "A", "B", "B2M") == []


def test_rglob_13_notebooks_embedded_source_tamper_and_bs1_gate_check(tmp_path: Path):
    """shards/ 하위 노트북의 _EMBEDDED_SOURCES 바이트 변조 탐지 및 certified_bs=1 빈 gates 거부를 검증합니다."""
    import shutil
    from auditcell_v2.verifier import verify_v2_code_and_notebooks

    # 1. 임시 복사본에서 shards 노트북의 _EMBEDDED_SOURCES만 변조(metadata 해시는 유지) -> 반드시 탐지돼야 함
    v2_copy = tmp_path / "v2_copy"
    shutil.copytree(V2_ROOT / "auditcell_v2", v2_copy / "auditcell_v2", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(V2_ROOT / "notebooks", v2_copy / "notebooks")
    shutil.copy2(V2_ROOT / "DESIGN_V2.md", v2_copy / "DESIGN_V2.md")
    shutil.copy2(V2_ROOT / "README.md", v2_copy / "README.md")

    ok0, errs0 = verify_v2_code_and_notebooks(v2_copy)
    assert ok0, errs0

    shard_nb_path = v2_copy / "notebooks" / "shards" / "v2_nb1_shard0_of_4.ipynb"
    nb = json.loads(shard_nb_path.read_text(encoding="utf-8"))
    # metadata 해시는 그대로 두고 부트스트랩 셀의 _EMBEDDED_SOURCES 문자열만 1바이트 변조
    boot_src = "".join(nb["cells"][1]["source"])
    assert "MODEL_ID" in boot_src
    tampered_src = boot_src.replace("AuditCell V2 고정 상수", "AuditCell V2 변조 상수", 1)
    assert tampered_src != boot_src
    nb["cells"][1]["source"] = [line + "\n" for line in tampered_src.splitlines()]
    shard_nb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding="utf-8")

    ok_tamper, errs_tamper = verify_v2_code_and_notebooks(v2_copy)
    assert not ok_tamper
    assert any("_EMBEDDED_SOURCES 실제 바이트 해시 불일치" in e and "shards/v2_nb1_shard0_of_4.ipynb" in e for e in errs_tamper)

    # 2. certified_batch_size=1인데 gates가 비어 있으면 Fail-Closed 거부
    art = tmp_path / "art_bs1"
    art.mkdir()
    atomic_write_json(art / "parity_gate.json", {"certified_batch_size": 1, "gates": []})
    cp = AtomicJSONLCheckpointer(art / "exp3a_repurposing_n100.jsonl")
    rows = []
    for cidx in range(10):
        for cond_tag, _, _, _ in REPURPOSING_CONDITIONS_6:
            rows.append({
                "run_key": f"EXP3A|{cond_tag}|C{cidx}|greedy",
                "cond": cond_tag, "cell_idx": cidx, "decode_mode": "greedy",
                "B2M": -0.1 if cond_tag == "Simva_5.0" else 0.05,
                "HLA-B": -0.1, "Immune_Vis": -0.05, "Mito_OXPHOS": -0.2, "GAPDH": -0.3, "Lipid_Synth": -0.04,
            })
    cp.append_many(rows)
    st = run_hypothesis_battery(rows, REPURPOSING_HYPOTHESIS_TESTS)
    atomic_write_json(art / "auditcell_v2_verified_results.json", {"exp3a_stats": st})
    write_sha256_manifest(
        art,
        ["parity_gate.json", "exp3a_repurposing_n100.jsonl", "auditcell_v2_verified_results.json"],
        art / "SHA256SUMS_V2.txt",
    )
    ok_empty_g, errs_empty_g = verify_v2_full_results(art, min_repurposing_cells=10, strict_complete=False)
    assert not ok_empty_g and any("gates" in e for e in errs_empty_g)

    # 실측 gates를 넣으면 통과
    atomic_write_json(
        art / "parity_gate.json",
        {"certified_batch_size": 1, "gates": [{"batch_size": 2, "n_probes": 8, "passed": False, "mean_r_res": 0.9088}]},
    )
    write_sha256_manifest(
        art,
        ["parity_gate.json", "exp3a_repurposing_n100.jsonl", "auditcell_v2_verified_results.json"],
        art / "SHA256SUMS_V2.txt",
    )
    ok_real_g, errs_real_g = verify_v2_full_results(art, min_repurposing_cells=10, strict_complete=False)
    assert ok_real_g, errs_real_g


def test_dedup_aromatic_strat_b2m_firing_bs1_determinism_and_clamp_sign_helpers():
    """중복 제거, 방향족 층화, B2M_Hit 발화율, bs=1 독립 중복 결정성, clamp_sign 민감도 요약 함수를 단위 검증합니다."""
    from dataclasses import dataclass
    import numpy as np
    from auditcell_v2.config import PATHWAY_MODULES
    from auditcell_v2.ground_truth import compare_five_baselines, summarize_exp1_clamp_sign_mode
    from auditcell_v2.smiles_audit import deduplicate_exp2_rows, summarize_exp2_aromatic_stratification
    from auditcell_v2.stats import summarize_exp3a_clamp_sign_sensitivity
    from auditcell_v2.verifier import audit_bs1_determinism, compute_b2m_firing_by_cond

    # 1. 중복 제거 (비방향족 약물 PubChem_Kek == RDKit_Arom 제거) 및 방향족 층화
    rows = [
        {"drug": "AromDrug", "cell_idx": 0, "variant": "RDKit_Arom", "variant_group": "exact_isomer", "exact_string_match": 0.0, "r_res": 0.30, "bpe_norm_lev": 0.7},
        {"drug": "AromDrug", "cell_idx": 0, "variant": "PubChem_Kek", "variant_group": "exact_isomer", "exact_string_match": 0.0, "r_res": 0.42, "bpe_norm_lev": 0.5},
        {"drug": "NonArom", "cell_idx": 0, "variant": "RDKit_Arom", "variant_group": "exact_isomer", "exact_string_match": 0.0, "r_res": 0.55, "bpe_norm_lev": 0.4},
        {"drug": "NonArom", "cell_idx": 0, "variant": "PubChem_Kek", "variant_group": "exact_isomer", "exact_string_match": 0.0, "r_res": 0.55, "bpe_norm_lev": 0.4},
    ]
    smap = {
        ("AromDrug", 0, "RDKit_Arom"): "c1ccccc1",
        ("AromDrug", 0, "PubChem_Kek"): "C1=CC=CC=C1",
        ("NonArom", 0, "RDKit_Arom"): "CCCCC",
        ("NonArom", 0, "PubChem_Kek"): "CCCCC",
    }
    dedup = deduplicate_exp2_rows(rows, smiles_map=smap)
    assert len(dedup) == 3

    strat = summarize_exp2_aromatic_stratification(rows, ["AromDrug"], ["NonArom"])
    assert strat["aromatic"]["n_drugs"] == 1
    assert strat["aromatic"]["variant_means"]["RDKit_Arom"]["r_res"] == 0.3
    assert strat["aromatic"]["variant_means"]["PubChem_Kek"]["r_res"] == 0.42
    assert strat["non_aromatic"]["variant_means"]["RDKit_Arom"]["r_res"] == 0.55

    # 2. B2M_Hit 우선 집계 + parse_residual_genes 폴백
    b2m_fire = compute_b2m_firing_by_cond([
        {"cond": "Simva_5.0", "B2M_Hit": "-B2M"},
        {"cond": "Simva_5.0", "B2M_Hit": "0"},
        {"cond": "Niclo_5.0", "text": "+GAPDH -B2M"},
        {"cond": "Niclo_5.0", "text": "+GAPDH B2M"},  # 부호 없는 B2M은 미발화
    ])
    assert b2m_fire["Simva_5.0"]["n_fired"] == 1 and b2m_fire["Simva_5.0"]["n_down"] == 1
    assert b2m_fire["Niclo_5.0"]["n_fired"] == 1 and b2m_fire["Niclo_5.0"]["n_down"] == 1

    # 3. bs=1 독립 중복 결정성 감사 (클론 제외)
    exp1_m = {"EXP1|DMSO|C0|bf16_greedy": {"text": "+A -B"}, "EXP1|DMSO|C4|bf16_greedy": {"text": "+C"}}
    exp2_m = {
        "EXP2|DMSO|Vehicle|C0|greedy": {"text": "+A -B"},
        "EXP2|DMSO|Vehicle|C4|greedy": {"text": "+C"},
        "EXP2|D1|RDKit_Arom|C0|greedy": {"text": "+X"},
        "EXP2|D1|NoStereo|C0|greedy": {"text": "+X"},
        "EXP2|D1|PubChem_Kek|C0|greedy": {"text": "+X", "dedup_source_run_key": "EXP2|D1|RDKit_Arom|C0|greedy"},
    }
    man_drugs = [{"drug": "D1", "variants": [
        {"variant": "RDKit_Arom", "smiles": "CCC"},
        {"variant": "NoStereo", "smiles": "CCC"},
        {"variant": "PubChem_Kek", "smiles": "CCC"},
    ]}]
    det = audit_bs1_determinism(exp1_m, exp2_m, man_drugs)
    assert det["n_pairs"] == 3 and det["n_exact_byte_matches"] == 3 and det["exact_match_pct"] == 100.0

    # 4. Exp 1 & Exp 3A clamp_sign 민감도 요약 검증 (저순위 -B2M 부호 반전이 clamp_sign=True에서 0으로 제거됨)
    @dataclass
    class _DummyCell:
        genes: list
        ctrl_expr: np.ndarray
        baseline: np.ndarray

    class _SignFlippingDecoder:
        input_dim = 12

        def predict(self, feats, ctrl_vals):
            # - 토큰(is_up=0)에 대해 양수(+0.01) 부호 반전을 고의로 반환
            return np.where(feats[:, 0] < 0.5, 0.01, 0.05).astype(np.float32)

    genes_all = sorted({g for gl in PATHWAY_MODULES.values() for g in gl} | {"B2M", "HLA-B", "STAT1", "GAPDH", "SERPINE1"})
    ctrl_v = np.ones(len(genes_all), dtype=np.float32) * 2.0
    base_v = np.ones(len(genes_all), dtype=np.float32) * 2.05
    cells = {i: _DummyCell(genes_all, ctrl_v, base_v) for i in range(4)}
    exp3a_synth = []
    for cidx in range(4):
        for cond_tag, _, _, _ in REPURPOSING_CONDITIONS_6:
            txt = "-B2M -HLA-B" if cond_tag == "Niclo_5.0" else ""
            exp3a_synth.append({"run_key": f"k|{cond_tag}|{cidx}", "cond": cond_tag, "cell_idx": cidx, "decode_mode": "greedy", "text": txt})
    sens3a = summarize_exp3a_clamp_sign_sensitivity(
        exp3a_synth, cells, _SignFlippingDecoder(), 12, PATHWAY_MODULES, REPURPOSING_HYPOTHESIS_TESTS
    )
    assert sens3a["sign_violation_audit_greedy"]["b2m_down_sign_inversions_by_cond"]["Niclo_5.0"]["n_b2m_sign_inverted"] == 4
    niclo_f = next(s for s in sens3a["n100_greedy"]["clamp_false_stats"] if s["cond_a"] == "Niclo_5.0" and s["metric"] == "B2M")
    niclo_t = next(s for s in sens3a["n100_greedy"]["clamp_true_stats"] if s["cond_a"] == "Niclo_5.0" and s["metric"] == "B2M")
    assert niclo_f["n_pos"] == 4 and niclo_t["n_pos"] == 0 and niclo_t["n_zero"] == 4

    # Exp 1 clamp_sign 요약 구조 확인
    g60 = [f"G{i}" for i in range(60)]
    t60 = {g: (1.0 if i % 2 == 0 else -1.0) * (60 - i) * 0.1 for i, g in enumerate(g60)}
    sc1 = compare_five_baselines(g60, t60, np.linspace(-0.1, 0.1, 60), np.linspace(-0.1, 0.1, 60), np.zeros(60), np.zeros(60), clipped_mean_delta_vec=np.linspace(-0.1, 0.1, 60))
    m1 = summarize_exp1_clamp_sign_mode([{"drug": "D0", **sc1}])
    assert m1["n_drugs"] == 1 and "top50_pearson_r" in m1["mean_pearson_r"]


def test_verifier_catches_fail_open_tampering_and_none_gate_gracefully(tmp_path: Path):
    """dummy clamp_sign, 누락 Exp 1 키, 변조된 aromatic_stratification/exp4/bs1 breakdown 및 n_probes=None 크래시 방어를 검증합니다."""
    import shutil
    from auditcell_v2.verifier import REQUIRED_V2_ARTIFACTS, REQUIRED_V2_FIGURE_RELS

    real_art = V2_ROOT / "artifacts"
    real_fig = V2_ROOT / "figures"
    if not (real_art / "SHA256SUMS_V2.txt").is_file():
        return

    def _clone_and_reseal(name: str):
        base = tmp_path / name
        art_c = base / "artifacts"
        fig_c = base / "figures"
        shutil.copytree(real_art, art_c)
        shutil.copytree(real_fig, fig_c)
        return art_c

    def _reseal(art_c: Path):
        write_sha256_manifest(
            art_c,
            list(REQUIRED_V2_ARTIFACTS) + list(REQUIRED_V2_FIGURE_RELS),
            art_c / "SHA256SUMS_V2.txt",
        )

    # 1. dummy clamp_sign + 삭제된 Exp 1 키 + verified_results Exp 1 변조 -> 모두 탐지
    a1 = _clone_and_reseal("t1")
    vr1 = json.loads((a1 / "auditcell_v2_verified_results.json").read_text(encoding="utf-8"))
    vr1["exp1_clamp_sign_sensitivity"] = {"fake": 1}
    vr1["exp3a_clamp_sign_sensitivity"] = {"fake": 1}
    vr1["exp1_win_raw_vs_mean_delta"]["delta_mean"] = 0.999
    atomic_write_json(a1 / "auditcell_v2_verified_results.json", vr1)
    sc1 = json.loads((a1 / "exp1_baseline_scorecard.json").read_text(encoding="utf-8"))
    sc1["clamp_sign_sensitivity"] = {"fake": 1}
    del sc1["win_raw_vs_mean_delta_clipped_top50_r"]
    atomic_write_json(a1 / "exp1_baseline_scorecard.json", sc1)
    _reseal(a1)
    ok1, errs1 = verify_v2_full_results(a1, min_repurposing_cells=100, strict_complete=True)
    assert not ok1
    assert any("win_raw_vs_mean_delta_clipped_top50_r" in e for e in errs1)
    assert any("exp1_win_raw_vs_mean_delta" in e for e in errs1)
    assert any("clamp_sign_sensitivity" in e for e in errs1)
    assert any("exp3a_clamp_sign_sensitivity" in e for e in errs1)

    # 2. aromatic_stratification 수치 변조 + exp4 ties/cap + bs1 breakdown 변조 -> 모두 탐지
    a2 = _clone_and_reseal("t2")
    bpe2 = json.loads((a2 / "exp2_bpe_root_cause.json").read_text(encoding="utf-8"))
    bpe2["aromatic_stratification"]["aromatic"]["variant_means"]["RDKit_Arom"]["r_res"] = 0.9999
    atomic_write_json(a2 / "exp2_bpe_root_cause.json", bpe2)
    vr2 = json.loads((a2 / "auditcell_v2_verified_results.json").read_text(encoding="utf-8"))
    vr2["exp4_quantization_summary"]["n_gt_top50_ties"] = 0
    vr2["exp4_quantization_summary"]["n_cap_2048_4bit"] = 0
    vr2["bs1_determinism_audit"]["breakdown"]["exp1_vs_exp2_dmso"]["n_exact"] = 0
    atomic_write_json(a2 / "auditcell_v2_verified_results.json", vr2)
    _reseal(a2)
    ok2, errs2 = verify_v2_full_results(a2, min_repurposing_cells=100, strict_complete=True)
    assert not ok2
    assert any("aromatic_stratification" in e for e in errs2)
    assert any("n_gt_top50_ties" in e for e in errs2)
    assert any("n_cap_2048_4bit" in e for e in errs2)
    assert any("bs1_determinism_audit" in e for e in errs2)

    # 3. parity_gate.json n_probes=None -> TypeError 크래시 없이 Fail-Closed 거부
    a3 = _clone_and_reseal("t3")
    pg3 = json.loads((a3 / "parity_gate.json").read_text(encoding="utf-8"))
    pg3["gates"][0]["n_probes"] = None
    atomic_write_json(a3 / "parity_gate.json", pg3)
    _reseal(a3)
    ok3, errs3 = verify_v2_full_results(a3, min_repurposing_cells=100, strict_complete=True)
    assert not ok3 and any("불완전합니다" in e for e in errs3)

    # 4. 실측 n=100 극소 p-value(6.24e-18)를 0.0으로 변조 + decoder_crosscheck_audit 변조 -> 반드시 탐지
    from auditcell_v2.verifier import _pvalue_close

    assert _pvalue_close(0.0, 0.0) is True
    assert _pvalue_close(0.0, 6.243608161416485e-18) is False
    assert _pvalue_close(6.243608161416485e-18, 0.0) is False
    assert _pvalue_close(6.243608161416485e-18, 6.243608161416485e-18) is True
    assert _pvalue_close(6.243608161416485e-18, 1.0e-16) is False
    assert _pvalue_close(-0.01, -0.01) is False
    assert _pvalue_close(1.5, 1.5) is False

    a4 = _clone_and_reseal("t4")
    vr4 = json.loads((a4 / "auditcell_v2_verified_results.json").read_text(encoding="utf-8"))
    assert 0.0 < float(vr4["exp3a_stats"][0]["wilcoxon_p"]) < 1e-15
    vr4["exp3a_stats"][0]["wilcoxon_p"] = 0.0
    vr4["decoder_crosscheck_audit"]["reconstruction_parity_audit"]["exp1_token_or_sv_mismatches"] = 5
    atomic_write_json(a4 / "auditcell_v2_verified_results.json", vr4)
    _reseal(a4)
    ok4, errs4 = verify_v2_full_results(a4, min_repurposing_cells=100, strict_complete=True)
    assert not ok4
    assert any("Wilcoxon p 불일치" in e for e in errs4)
    assert any("exp1_token_or_sv_mismatches" in e for e in errs4)

    # 5. 음수 max_abs_diff, None 필드, dummy clamp_true_stats([{}]*13), 양쪽 누락 sign_violation_audit -> 크래시 없이 탐지
    a5 = _clone_and_reseal("t5")
    vr5 = json.loads((a5 / "auditcell_v2_verified_results.json").read_text(encoding="utf-8"))
    vr5["decoder_crosscheck_audit"]["reconstruction_parity_audit"]["exp1_n_rows_checked"] = None
    vr5["decoder_crosscheck_audit"]["reconstruction_parity_audit"]["exp3a_score_max_abs_diff"] = -0.1
    vr5["decoder_crosscheck_audit"]["exp1_sign_violation_audit"] = None
    vr5["decoder_crosscheck_audit"]["exp1_vs_exp3a_celecoxib_c0_c9"]["n_cells"] = None
    vr5["exp3a_clamp_sign_sensitivity"]["n100_greedy"]["clamp_true_stats"] = [{} for _ in range(13)]
    atomic_write_json(a5 / "auditcell_v2_verified_results.json", vr5)
    sc5 = json.loads((a5 / "exp1_baseline_scorecard.json").read_text(encoding="utf-8"))
    sc5["sign_violation_audit"] = None
    atomic_write_json(a5 / "exp1_baseline_scorecard.json", sc5)
    _reseal(a5)
    ok5, errs5 = verify_v2_full_results(a5, min_repurposing_cells=100, strict_complete=True)
    assert not ok5
    assert any("exp1_n_rows_checked" in e for e in errs5)
    assert any("exp3a_score_max_abs_diff" in e for e in errs5)
    assert any("exp1_sign_violation_audit" in e for e in errs5)
    assert any("exp1_vs_exp3a_celecoxib_c0_c9" in e for e in errs5)
    assert any("clamp_true_stats" in e for e in errs5)


def test_nb2_and_nb3_aggregation_cells_execute_dynamically_without_hardcoding(tmp_path: Path):
    """NB2-2 및 NB3-3 집계 셀을 합성 데이터로 실행해 동적 sparsity_audit·res_lfc 경로가 정상 동작하는지 검증합니다."""
    import numpy as np
    import pandas as pd
    from auditcell_v2.config import CORE_V1_DRUGS
    from auditcell_v2.decoder import reconstruct_expression
    from auditcell_v2.ground_truth import (
        compare_five_baselines,
        resolve_cell_line_gt_entry,
        summarize_baseline_comparison,
        summarize_exp1_clamp_sign_mode,
    )
    from auditcell_v2.metrics import jaccard_signed, residual_pearson_r, sign_flip_rate
    from auditcell_v2.prompts import build_cellgemma_prompt, build_crispr_perturbation_text, build_drug_perturbation_text

    class _Cell:
        def __init__(self, genes, cidx):
            self.genes = genes
            self.cell_idx = cidx
            self.cell_id = f"C{cidx}"
            self.cell_line = "UNKNOWN"
            self.ctrl_expr = np.ones(len(genes), dtype=np.float32) * 1.5
            self.mean_vec = np.linspace(-0.2, 0.2, len(genes), dtype=np.float32)
            self.baseline = np.maximum(0.0, self.ctrl_expr + self.mean_vec)

    class _Dec:
        input_dim = 12
        def predict(self, feats, ctrl_vals):
            return np.where(feats[:, 0] > 0.5, 0.3, -0.3).astype(np.float32)

    genes = [f"G{i}" for i in range(60)]
    dec = _Dec()

    # NB2-2 실행: 합성 데이터에 daptomycin이 없으므로 하드코딩 문구가 나와서는 안 됨
    nb2 = json.loads((V2_ROOT / "notebooks" / "v2_nb2_ground_truth_and_quantization_benchmark.ipynb").read_text(encoding="utf-8"))
    nb2_2_src = "".join(nb2["cells"][4]["source"])
    art2 = tmp_path / "nb2"
    art2.mkdir()
    drugs = [{"drug": f"SynthD{i}", "drug_upper": f"SYNTHD{i}", "tahoe_orig_smiles": "CCO", "default_conc": "5.0 uM"} for i in range(4)]
    gt2 = {
        "pan_cell_line": {
            f"SYNTHD{i}": {
                "lfc": {g: float((1 if j % 2 == 0 else -1) * (60 - j) * 0.1) for j, g in enumerate(genes)},
                "padj": {g: 0.01 for g in genes},
            }
            for i in range(4)
        },
        "by_cell_line": {},
    }
    cp1 = AtomicJSONLCheckpointer(art2 / "exp1_ground_truth_tahoe.jsonl")
    cp1.append_many([
        {"run_key": f"EXP1|{dn}|C{ci}|bf16_greedy", "drug": dn, "drug_upper": dn.upper(), "cell_idx": ci, "text": "+G0 -G1" if dn != "DMSO" else ""}
        for dn in (["DMSO"] + [f"SynthD{i}" for i in range(4)])
        for ci in range(10)
    ])
    ns2 = {
        "ARTIFACTS_DIR": art2, "NUM_SHARDS": 1, "SHARD_IDX": -1, "CERTIFIED_BS": 1,
        "model": None, "tokenizer": None, "manifest": {"drugs": drugs, "cell_line_alias_map": {}}, "tahoe_gt": gt2,
        "cells_10": {i: _Cell(genes, i) for i in range(10)}, "tahoe_decoder": dec, "dec_cfg": {"input_dim": 12},
        "CORE_V1_DRUGS": CORE_V1_DRUGS, "DEFAULT_MAX_NEW_TOKENS": 2048,
        "AtomicJSONLCheckpointer": AtomicJSONLCheckpointer, "atomic_write_json": atomic_write_json,
        "get_shard_jsonl_path": lambda p, s, n: p,
        "load_completed_with_shards": lambda p: (AtomicJSONLCheckpointer(p).load_completed(), 0),
        "merge_shards_into_main": lambda p: len(AtomicJSONLCheckpointer(p).load_completed()),
        "select_shard_items": lambda items, s, n: items,
        "reconstruct_expression": reconstruct_expression,
        "compare_five_baselines": compare_five_baselines,
        "resolve_cell_line_gt_entry": resolve_cell_line_gt_entry,
        "summarize_baseline_comparison": summarize_baseline_comparison,
        "summarize_exp1_clamp_sign_mode": summarize_exp1_clamp_sign_mode,
        "build_cellgemma_prompt": build_cellgemma_prompt,
        "build_drug_perturbation_text": build_drug_perturbation_text,
        "np": np, "pd": pd,
    }
    exec(nb2_2_src, ns2)  # noqa: S102
    sc_out = json.loads((art2 / "exp1_baseline_scorecard.json").read_text(encoding="utf-8"))
    assert "daptomycin" not in sc_out["sparsity_audit"]["zero_floor_clipped_emitted_note"].lower()
    assert "clamp_true" in sc_out["clamp_sign_sensitivity"]

    # NB3-3 실행: Replogle GT 활성 시 res_lfc 경로가 정상 채점돼야 함
    nb3 = json.loads((V2_ROOT / "notebooks" / "v2_nb3_n100_repurposing_and_k562_crispr.ipynb").read_text(encoding="utf-8"))
    nb3_3_src = "".join(nb3["cells"][5]["source"])
    art3 = tmp_path / "nb3"
    art3.mkdir()
    cp3b = AtomicJSONLCheckpointer(art3 / "exp3b_k562_crispr.jsonl")
    cp3b.append_many([
        {"run_key": f"EXP3B|{cn}|K562_C{ci}|greedy", "cond": cn, "target_gene": tg, "cond_group": cg, "cell_idx": ci, "n_res": 2, "cos_mean_delta": 0.5, "l2_vs_md": 1.2, "text": "+G0 -G1" if cg != "Null" else "+G2"}
        for ci in range(2)
        for cn, tg, cg in [("G0_KG", "G0", "KG"), ("G0_NoKG", "G0", "NoKG"), ("CRISPR_NTC", "NTC", "Null"), ("CRISPR_FakeGene", "FAKEGENE999", "Null")]
    ])
    ns3 = {
        "ARTIFACTS_DIR": art3, "NUM_SHARDS": 1, "SHARD_IDX": -1, "CERTIFIED_BS": 1,
        "N_K562_CELLS": 2, "model": None, "tokenizer": None,
        "manifest": {"k562_targets": [{"gene": "G0", "kg_sentence": "G0 desc"}]},
        "k562_gt": {"available": True, "targets": {"G0": {"lfc": {g: float((1 if j % 2 == 0 else -1) * (60 - j) * 0.1) for j, g in enumerate(genes)}}}},
        "k562_cells": {i: _Cell(genes, i) for i in range(2)}, "k562_dec": dec, "k562_in_dim": 12,
        "DEFAULT_MAX_NEW_TOKENS": 2048,
        "AtomicJSONLCheckpointer": AtomicJSONLCheckpointer, "atomic_write_json": atomic_write_json,
        "get_shard_jsonl_path": lambda p, s, n: p,
        "load_completed_with_shards": lambda p: (AtomicJSONLCheckpointer(p).load_completed(), 0),
        "merge_shards_into_main": lambda p: len(AtomicJSONLCheckpointer(p).load_completed()),
        "select_shard_items": lambda items, s, n: items,
        "reconstruct_expression": reconstruct_expression,
        "compare_five_baselines": compare_five_baselines,
        "residual_pearson_r": residual_pearson_r,
        "jaccard_signed": jaccard_signed,
        "sign_flip_rate": sign_flip_rate,
        "build_cellgemma_prompt": build_cellgemma_prompt,
        "build_crispr_perturbation_text": build_crispr_perturbation_text,
        "comp_3a": {}, "np": np, "pd": pd,
    }
    exec(nb3_3_src, ns3)  # noqa: S102
    sum3b = json.loads((art3 / "exp3b_k562_summary.json").read_text(encoding="utf-8"))
    assert sum3b["n_replogle_gt_targets_scored"] == 1



