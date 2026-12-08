"""프롬프트 조립, 셀 로더, 잔차 유전자 파서, Stage 2 NumPy 디코더 단위 테스트."""

from pathlib import Path
import sys
import warnings
import numpy as np
import pytest

V2_ROOT = Path(__file__).resolve().parents[1]
if str(V2_ROOT) not in sys.path:
    sys.path.insert(0, str(V2_ROOT))

from auditcell_v2.decoder import (  # noqa: E402
    NumpyExpressionDecoder,
    build_task_onehot,
    reconstruct_expression,
)
from auditcell_v2.prompts import (  # noqa: E402
    build_cellgemma_prompt,
    build_crispr_perturbation_text,
    build_drug_perturbation_text,
    extract_cell_line_label,
    load_control_cell,
    parse_residual_genes,
    top_genes_sentence,
    wrap_gemma_chat_turn,
)


def _make_identity_like_decoder(input_dim: int = 12, hidden_dims=(4,), bias_out: float = 0.0):
    """예측 가능한 출력(특정 가중치/편향)을 내는 합성 NumpyExpressionDecoder를 생성합니다."""
    d_in = input_dim + 1
    h0 = hidden_dims[0]
    w1 = np.zeros((h0, d_in), dtype=np.float32)
    # feature[0] = is_up, feature[1] = rank -> h[0] = is_up, h[1] = rank
    w1[0, 0] = 1.0
    w1[1, 1] = 1.0
    b1 = np.zeros(h0, dtype=np.float32)
    # x = +0.5 * is_up - 0.3 * (1 - is_up) + bias_out -> 간단히 0.8*is_up + bias_out
    w2 = np.zeros((1, h0), dtype=np.float32)
    w2[0, 0] = 0.8
    w2[0, 1] = -0.05
    b2 = np.array([bias_out], dtype=np.float32)
    sd = {
        "bn0.weight": np.ones(d_in, dtype=np.float32),
        "bn0.bias": np.zeros(d_in, dtype=np.float32),
        "bn0.running_mean": np.zeros(d_in, dtype=np.float32),
        "bn0.running_var": np.ones(d_in, dtype=np.float32),
        "mlp.1.weight": w1,
        "mlp.1.bias": b1,
        "mlp.3.weight": w2,
        "mlp.3.bias": b2,
    }
    return NumpyExpressionDecoder(input_dim=input_dim, hidden_dims=hidden_dims, state_dict=sd)


def test_load_control_cell_and_baseline_clamping():
    controls = {
        "tahoe": {
            "genes": ["b2m", "GAPDH", "MT-CO3"],
            "cells": [
                {
                    "cell_id": "cell_0",
                    "Cell_ID_DepMap": "ACH-000123",
                    "expression": [1.0, 0.1, 0.0],
                }
            ],
        }
    }
    md = {"B2M": 0.05, "gapdh": -0.5, "MT-CO3": -0.2}
    rec = load_control_cell(controls, "tahoe", 0, md)
    assert rec.genes == ["B2M", "GAPDH", "MT-CO3"]
    assert rec.cell_line == "ACH-000123"
    assert np.allclose(rec.baseline, [1.05, 0.0, 0.0], atol=1e-6)

    with pytest.raises(KeyError):
        load_control_cell(controls, "missing", 0, md)
    with pytest.raises(IndexError):
        load_control_cell(controls, "tahoe", 5, md)


def test_extract_cell_line_label_fallbacks():
    assert extract_cell_line_label({"cell_line": "A549"}) == "A549"
    assert extract_cell_line_label({"Cell_ID_DepMap": "ACH-0001", "cell_line": "A549"}) == "ACH-0001"
    assert extract_cell_line_label({"other": 123}) == "UNKNOWN"


def test_top_genes_and_prompt_formatting():
    genes = ["G1", "G2", "G3", "G4"]
    expr = np.array([0.0, 3.2, 1.5, 5.0], dtype=np.float32)
    assert top_genes_sentence(expr, genes, k=2) == "G4 G2"
    assert top_genes_sentence(expr, genes, k=10) == "G4 G2 G3"
    assert top_genes_sentence(expr, genes, k=0) == ""

    pert = build_drug_perturbation_text("Simvastatin", "CCC", "5.0 uM")
    prompt = build_cellgemma_prompt(pert, genes, expr, expr, top_k=2)
    assert "Drug name: Simvastatin" in prompt
    assert "Source: G4 G2" in prompt
    assert prompt.endswith("Target: ")

    wrapped = wrap_gemma_chat_turn(prompt)
    assert wrapped.startswith("<bos><|turn>user\n")
    assert wrapped.endswith("<turn|>\n<|turn>model\n")
    assert build_crispr_perturbation_text("  MYC  ") == "Gene knockdown: MYC"


def test_parse_residual_genes_dedup_and_edge_cases():
    g2i = {"B2M": 0, "GAPDH": 1, "HLA-B": 2}
    up, dn = parse_residual_genes("+b2m -GAPDH +B2M -b2m +UNKNOWN + - -hla-b", g2i)
    assert up == ["B2M"]
    assert dn == ["GAPDH", "HLA-B"]
    assert parse_residual_genes("", g2i) == ([], [])


def test_numpy_decoder_zero_boundary_and_eps_safety():
    dec_neg = _make_identity_like_decoder(input_dim=12, bias_out=-0.4)
    task_oh = build_task_onehot(12)
    assert len(task_oh) == 8 and task_oh[-1] == 1.0
    assert build_task_onehot(4) == []
    with pytest.raises(ValueError):
        build_task_onehot(3)

    feats = np.array(
        [
            [0.0, 0.0, 10.0, 10.0] + task_oh,
            [1.0, 0.0, 10.0, 10.0] + task_oh,
            [1.0, 0.0, 10.0, 10.0] + task_oh,
        ],
        dtype=np.float32,
    )
    # ctrl=0.0, ctrl=1e-6 (ctrl_safe==0 경계), ctrl=2.0 모두 경고/NaN 없이 계산돼야 함
    ctrls = np.array([0.0, 1e-6, 2.0], dtype=np.float32)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = dec_neg.predict(feats, ctrls)
    assert len(caught) == 0
    assert np.all(np.isfinite(out))
    # ctrl=0.0 + neg_delta >= -1e-5 비음수 경계 안전성
    assert float(0.0 + out[0]) >= -1e-5
    # 양수 분기 (x = 0.8 - 0.4 = +0.4) -> out ≈ 0.4 + 1e-6
    assert abs(float(out[2]) - 0.4) < 1e-5


def test_reconstruct_expression_sign_violation_audit_and_clamp():
    # is_up=0, rank=0일 때 x = +0.05(부호 위반!)가 나오도록 편향 설정
    dec_buggy = _make_identity_like_decoder(input_dim=12, bias_out=0.05)
    genes = ["B2M", "GAPDH", "SCD"]
    ctrl = np.array([2.0, 1.5, 1.0], dtype=np.float32)
    base = np.array([2.05, 1.4, 1.0], dtype=np.float32)

    # 기본(공식 미수정) 모드: 위반 계측, 값 유지
    res_raw = reconstruct_expression("-B2M +GAPDH", genes, ctrl, base, dec_buggy, input_dim=12, clamp_sign=False)
    assert res_raw.sign_violation_count == 1
    assert res_raw.max_sign_violation > 0.04
    assert res_raw.sign_violating_genes[0][0] == "B2M"
    assert res_raw.res_lfc[0] > 0.04

    # 클램프 모드: 위반 계측 유지하되 잔차는 0으로 보정
    res_clamped = reconstruct_expression("-B2M +GAPDH", genes, ctrl, base, dec_buggy, input_dim=12, clamp_sign=True)
    assert res_clamped.sign_violation_count == 1
    assert abs(float(res_clamped.res_lfc[0])) < 1e-6

    # 빈 텍스트: 잔차 0, pred_expr == baseline
    res_empty = reconstruct_expression("", genes, ctrl, base, dec_buggy, input_dim=12)
    assert np.allclose(res_empty.pred_expr, base)
    assert np.allclose(res_empty.res_lfc, 0.0)


def test_numpy_decoder_x_zero_at_ctrl_eps_no_nan():
    """x == 0.0과 ctrl == 1e-6 경계에서 0/0 NaN 특이점이 발생하지 않아야 합니다."""
    d_in = 5
    sd = {
        "bn0.weight": np.ones(d_in, dtype=np.float32),
        "bn0.bias": np.zeros(d_in, dtype=np.float32),
        "bn0.running_mean": np.zeros(d_in, dtype=np.float32),
        "bn0.running_var": np.ones(d_in, dtype=np.float32),
        "mlp.1.weight": np.zeros((2, d_in), dtype=np.float32),
        "mlp.1.bias": np.zeros(2, dtype=np.float32),
        "mlp.3.weight": np.zeros((1, 2), dtype=np.float32),
        "mlp.3.bias": np.zeros(1, dtype=np.float32),
    }
    dec = NumpyExpressionDecoder(input_dim=4, hidden_dims=(2,), state_dict=sd)
    out = dec.predict(np.zeros((2, 4), dtype=np.float32), np.array([1e-6, 0.0], dtype=np.float32))
    assert np.all(np.isfinite(out))
    assert np.allclose(out, 1e-6, atol=1e-9)
