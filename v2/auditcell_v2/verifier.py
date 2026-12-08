"""AuditCell V2 Fail-Closed 정합성 및 통계 검증 모듈."""

import ast
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np

from .checkpoint import AtomicJSONLCheckpointer, sha256_file, verify_sha256_manifest
from .config import (
    DEFAULT_MAX_NEW_TOKENS,
    PINNED_COMMIT_SHA,
    REPURPOSING_HYPOTHESIS_TESTS,
    SMILES_VARIANT_NAMES,
)
from .ground_truth import summarize_baseline_comparison, summarize_exp1_clamp_sign_mode
from .prompts import parse_residual_genes
from .smiles_audit import (
    analyze_bpe_drug_level,
    deduplicate_exp2_rows,
    summarize_exp2_aromatic_stratification,
)
from .stats import run_hypothesis_battery

# 완전 봉인 V2 릴리스 필수 아티팩트 16종 및 출판용 그림 8종 (총 24파일)
REQUIRED_V2_ARTIFACTS: Tuple[str, ...] = (
    "v2_experiment_manifest.json",
    "tahoe_pseudobulk_gt.json",
    "k562_replogle_gt.json",
    "parity_gate.json",
    "exp1_ground_truth_tahoe.jsonl",
    "exp1_baseline_scorecard.json",
    "exp2_smiles_audit.jsonl",
    "exp2_smiles_stochastic.jsonl",
    "exp2_stochastic_summary.json",
    "exp2_smiles_summary.csv",
    "exp2_bpe_root_cause.json",
    "exp3a_repurposing_n100.jsonl",
    "exp3b_k562_crispr.jsonl",
    "exp3b_k562_summary.json",
    "exp4_quantization_15drugs.jsonl",
    "auditcell_v2_verified_results.json",
)

REQUIRED_V2_FIGURE_RELS: Tuple[str, ...] = (
    "../figures/fig_v2_1_ground_truth_baselines.png",
    "../figures/fig_v2_1_ground_truth_baselines.pdf",
    "../figures/fig_v2_2_smiles_30drugs_bpe_rootcause.png",
    "../figures/fig_v2_2_smiles_30drugs_bpe_rootcause.pdf",
    "../figures/fig_v2_3_repurposing_n100_stratified.png",
    "../figures/fig_v2_3_repurposing_n100_stratified.pdf",
    "../figures/fig_v2_4_crispr_and_quantization.png",
    "../figures/fig_v2_4_crispr_and_quantization.pdf",
)


def _pvalue_close(a: float, b: float, rel_tol: float = 1e-3, abs_floor: float = 0.0) -> bool:
    """극소 p-value(예: 6.24e-18)와 0.0의 변조 및 [0, 1] 범위 이탈을 놓치지 않도록 엄격한 상대 허용오차로 비교합니다."""
    if not (math.isfinite(a) and math.isfinite(b)):
        return False
    if a < 0.0 or b < 0.0 or a > 1.0 or b > 1.0:
        return False
    if a == 0.0 and b == 0.0:
        return True
    if (a == 0.0) != (b == 0.0):
        return False
    return abs(a - b) <= max(abs_floor, rel_tol * max(abs(a), abs(b)))


def _safe_int(val: Any) -> Optional[int]:
    """None·bool·비정수 입력에서 TypeError 없이 정수로 변환하거나 None을 반환합니다."""
    if isinstance(val, bool) or val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _safe_float(val: Any) -> Optional[float]:
    """None·bool·비유한 입력에서 TypeError 없이 유한 실수로 변환하거나 None을 반환합니다."""
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _check_jsonl_strict(jsonl_path: Path) -> Tuple[List[Dict[str, Any]], int, int]:
    """JSONL 파일을 직접 스캔해 (유효 레코드 리스트, 손상 라인 수, 중복 run_key 수)를 반환합니다."""
    rows: List[Dict[str, Any]] = []
    seen_keys = set()
    corrupt = 0
    dups = 0
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                corrupt += 1
                continue
            if not isinstance(rec, dict) or "run_key" not in rec:
                corrupt += 1
                continue
            rk = str(rec["run_key"])
            if rk in seen_keys:
                dups += 1
            seen_keys.add(rk)
            rows.append(rec)
    return rows, corrupt, dups


def _parse_sha256_manifest_entries(manifest_path: Path) -> List[str]:
    """SHA256SUMS_V2.txt에 기록된 상대 경로 목록을 파싱합니다."""
    entries: List[str] = []
    for raw in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split("  ", 1)
        if len(parts) == 2:
            entries.append(parts[1])
    return entries


def _strip_colab_magics(source: str) -> str:
    """노트북 코드 셀의 IPython/Colab 매직(`!`, `%`) 라인을 주석 처리해 AST 검사를 가능하게 합니다."""
    cleaned_lines: List[str] = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("!") or stripped.startswith("%"):
            cleaned_lines.append("# " + line)
        else:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def _extract_bootstrap_embedded_dicts(
    cells: Sequence[Mapping[str, Any]],
) -> Tuple[Optional[Dict[str, str]], Optional[Dict[str, str]]]:
    """노트북 부트스트랩 셀 AST에서 `_EMBEDDED_SOURCES` 및 `_EXPECTED_HASHES` 딕셔너리를 추출합니다."""
    embedded_sources: Optional[Dict[str, str]] = None
    expected_hashes: Optional[Dict[str, str]] = None
    for cell in cells:
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if "_EMBEDDED_SOURCES" not in src:
            continue
        try:
            tree = ast.parse(_strip_colab_magics(src))
        except SyntaxError:
            continue
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "_EMBEDDED_SOURCES":
                    val = ast.literal_eval(node.value)
                    if isinstance(val, dict):
                        embedded_sources = {str(k): str(v) for k, v in val.items()}
                elif isinstance(tgt, ast.Name) and tgt.id == "_EXPECTED_HASHES":
                    val = ast.literal_eval(node.value)
                    if isinstance(val, dict):
                        expected_hashes = {str(k): str(v) for k, v in val.items()}
        if embedded_sources is not None:
            break
    return embedded_sources, expected_hashes


def compute_b2m_firing_by_cond(repurp_greedy_rows: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Exp 3A 조건별 B2M 잔차 토큰 발화율(`B2M_Hit` 우선, 미기록 시 `parse_residual_genes` 파싱)을 집계합니다."""
    by_cond: Dict[str, List[Mapping[str, Any]]] = {}
    for row in repurp_greedy_rows:
        by_cond.setdefault(str(row.get("cond", "")), []).append(row)

    out: Dict[str, Dict[str, Any]] = {}
    b2m_idx = {"B2M": 0}
    for cond_name in sorted(by_cond.keys()):
        rows = by_cond[cond_name]
        n_fired = 0
        n_up = 0
        n_dn = 0
        for r in rows:
            if "B2M_Hit" in r and r["B2M_Hit"] is not None:
                hit = str(r["B2M_Hit"]).strip()
                if hit == "+B2M":
                    n_fired += 1
                    n_up += 1
                elif hit == "-B2M":
                    n_fired += 1
                    n_dn += 1
                elif hit != "0" and hit != "":
                    n_fired += 1
            elif "text" in r and r["text"] is not None:
                up, dn = parse_residual_genes(str(r["text"]), b2m_idx)
                if "B2M" in up:
                    n_fired += 1
                    n_up += 1
                elif "B2M" in dn:
                    n_fired += 1
                    n_dn += 1
            elif "B2M" in r and r["B2M"] is not None:
                if abs(float(r["B2M"]) - 0.057676) > 1e-4:
                    n_fired += 1
        n_tot = len(rows)
        out[cond_name] = {
            "n_fired": n_fired,
            "n_up": n_up,
            "n_down": n_dn,
            "n_total": n_tot,
            "pct": round(100.0 * n_fired / max(1, n_tot), 2),
        }
    return out


def compute_token_cap_hit_rates(
    artifacts_dir: Path,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> Dict[str, Dict[str, Any]]:
    """존재하는 전 6개 실험 JSONL에서 `max_new_tokens`(2048) 상한 도달률을 일괄 집계합니다."""
    rates: Dict[str, Dict[str, Any]] = {}

    def _entry(rows: Sequence[Mapping[str, Any]], tok_key: str = "n_gen_tokens") -> Dict[str, Any]:
        n_tot = len(rows)
        n_cap = sum(1 for r in rows if int(r.get(tok_key, 0) or 0) >= int(max_new_tokens))
        return {
            "n_cap": n_cap,
            "n_total": n_tot,
            "pct": round(100.0 * n_cap / max(1, n_tot), 2),
        }

    file_specs = (
        ("exp1_tahoe", "exp1_ground_truth_tahoe.jsonl", "n_gen_tokens"),
        ("exp2_greedy", "exp2_smiles_audit.jsonl", "n_gen_tokens"),
        ("exp2_stoch", "exp2_smiles_stochastic.jsonl", "n_gen_tokens"),
        ("exp3b_k562", "exp3b_k562_crispr.jsonl", "n_gen_tokens"),
        ("exp4_4bit", "exp4_quantization_15drugs.jsonl", "n_gen_tokens_4bit"),
    )
    for key, fname, tok_key in file_specs:
        fpath = artifacts_dir / fname
        if fpath.is_file():
            rows = list(AtomicJSONLCheckpointer(fpath).load_completed().values())
            if rows and any(tok_key in r for r in rows):
                rates[key] = _entry(rows, tok_key)
                if key == "exp4_4bit":
                    drug_rows = [r for r in rows if r.get("drug") != "DMSO"]
                    if drug_rows:
                        rates["exp4_4bit_drugs"] = _entry(drug_rows, tok_key)

    exp3a_path = artifacts_dir / "exp3a_repurposing_n100.jsonl"
    if exp3a_path.is_file():
        rows_3a = list(AtomicJSONLCheckpointer(exp3a_path).load_completed().values())
        greedy_3a = [r for r in rows_3a if r.get("decode_mode", "greedy") == "greedy"]
        stoch_3a = [r for r in rows_3a if r.get("decode_mode") == "temp0.7"]
        if greedy_3a and any("n_gen_tokens" in r for r in greedy_3a):
            rates["exp3a_greedy"] = _entry(greedy_3a, "n_gen_tokens")
            by_cond: Dict[str, List[Mapping[str, Any]]] = {}
            for r in greedy_3a:
                by_cond.setdefault(str(r.get("cond", "")), []).append(r)
            for cname in sorted(by_cond.keys()):
                rates[f"exp3a_greedy_{cname}"] = _entry(by_cond[cname], "n_gen_tokens")
        if stoch_3a and any("n_gen_tokens" in r for r in stoch_3a):
            rates["exp3a_stoch"] = _entry(stoch_3a, "n_gen_tokens")

    return rates


def audit_bs1_determinism(
    exp1_map: Mapping[str, Mapping[str, Any]],
    exp2_map: Mapping[str, Mapping[str, Any]],
    manifest_drugs: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """봉인 JSONL 내 독립 실행(클론 제외) 중복 프롬프트 쌍의 `bs=1` 바이트 결정성을 집계합니다."""
    ns_rd_total = ns_rd_exact = 0
    kek_rd_total = kek_rd_exact = 0
    dmso_total = dmso_exact = 0

    for d_obj in manifest_drugs:
        dn = str(d_obj.get("drug", ""))
        vmap = {str(v.get("variant", "")): str(v.get("smiles", "")) for v in d_obj.get("variants", [])}
        for cidx in (0, 4):
            rk_rd = f"EXP2|{dn}|RDKit_Arom|C{cidx}|greedy"
            rk_ns = f"EXP2|{dn}|NoStereo|C{cidx}|greedy"
            rk_kk = f"EXP2|{dn}|PubChem_Kek|C{cidx}|greedy"
            if vmap.get("NoStereo") and vmap.get("NoStereo") == vmap.get("RDKit_Arom"):
                if rk_rd in exp2_map and rk_ns in exp2_map:
                    r1, r2 = exp2_map[rk_rd], exp2_map[rk_ns]
                    if r1.get("dedup_source_run_key") is None and r2.get("dedup_source_run_key") is None:
                        ns_rd_total += 1
                        if str(r1.get("text", "")) == str(r2.get("text", "")):
                            ns_rd_exact += 1
            if vmap.get("PubChem_Kek") and vmap.get("PubChem_Kek") == vmap.get("RDKit_Arom"):
                if rk_rd in exp2_map and rk_kk in exp2_map:
                    r1, r2 = exp2_map[rk_rd], exp2_map[rk_kk]
                    if r1.get("dedup_source_run_key") is None and r2.get("dedup_source_run_key") is None:
                        kek_rd_total += 1
                        if str(r1.get("text", "")) == str(r2.get("text", "")):
                            kek_rd_exact += 1

    for cidx in (0, 4):
        k1 = f"EXP1|DMSO|C{cidx}|bf16_greedy"
        k2 = f"EXP2|DMSO|Vehicle|C{cidx}|greedy"
        if k1 in exp1_map and k2 in exp2_map:
            dmso_total += 1
            if str(exp1_map[k1].get("text", "")) == str(exp2_map[k2].get("text", "")):
                dmso_exact += 1

    total_pairs = ns_rd_total + kek_rd_total + dmso_total
    exact_pairs = ns_rd_exact + kek_rd_exact + dmso_exact
    return {
        "n_pairs": total_pairs,
        "n_exact_byte_matches": exact_pairs,
        "exact_match_pct": round(100.0 * exact_pairs / max(1, total_pairs), 2) if total_pairs > 0 else None,
        "breakdown": {
            "exp2_nostereo_eq_rdkit_arom": {"n_pairs": ns_rd_total, "n_exact": ns_rd_exact},
            "exp2_pubchem_kek_eq_rdkit_arom": {"n_pairs": kek_rd_total, "n_exact": kek_rd_exact},
            "exp1_vs_exp2_dmso": {"n_pairs": dmso_total, "n_exact": dmso_exact},
        },
    }


def verify_v1_untouched(repo_root: Path) -> Tuple[bool, str]:
    """기존 V1 SHA256SUMS.txt 20/20 잠금이 100% 무손상인지 검증합니다."""
    sums_path = repo_root / "SHA256SUMS.txt"
    if not sums_path.is_file():
        return False, f"V1 SHA256SUMS.txt를 찾을 수 없습니다: {sums_path}"
    checked, failures = verify_sha256_manifest(repo_root, sums_path)
    if failures:
        return False, f"V1 무결성 실패 ({len(failures)}건): {failures[:3]}"
    if checked != 20:
        return False, f"V1 예상 파일 수(20)와 불일치합니다: {checked}"
    return True, f"V1 SHA-256 잠금 {checked}/{checked} 무결성 확인 (0 failures)"


def verify_v2_code_and_notebooks(v2_root: Path) -> Tuple[bool, List[str]]:
    """V2 파이썬 모듈 구문, 턴키 노트북 JSON/AST 정합성, 내장 모듈 동기화 해시를 검증합니다."""
    errors: List[str] = []
    pkg_dir = v2_root / "auditcell_v2"
    nb_dir = v2_root / "notebooks"

    if not pkg_dir.is_dir():
        return False, [f"패키지 디렉터리가 없습니다: {pkg_dir}"]

    # 1. 모든 파이썬 소스 파일 AST 검증 및 해시 수집
    pkg_hashes: Dict[str, str] = {}
    py_files = sorted(pkg_dir.glob("*.py"))
    if not py_files:
        errors.append("auditcell_v2/*.py 파일이 없습니다.")
    for py_path in py_files:
        src = py_path.read_text(encoding="utf-8")
        try:
            ast.parse(src, filename=str(py_path))
        except SyntaxError as exc:
            errors.append(f"구문 오류 ({py_path.name}): {exc}")
        pkg_hashes[py_path.name] = sha256_file(py_path)

    # 2. DESIGN_V2.md 및 README.md 물결표(~) 금지 및 필수 문서 존재 확인
    for md_name in ("DESIGN_V2.md", "README.md"):
        md_path = v2_root / md_name
        if not md_path.is_file():
            errors.append(f"v2/{md_name}가 없습니다.")
        else:
            md_text = md_path.read_text(encoding="utf-8")
            if "~" in md_text:
                errors.append(f"v2/{md_name}에 금지된 물결표(~)가 포함되어 있습니다.")

    # 3. 노트북 JSON / AST / 메타데이터 해시 및 부트스트랩 `_EMBEDDED_SOURCES` 실제 바이트 해시 검증 (최상위 5개 + shards 8개 = 13개 전수)
    nb_files = sorted(nb_dir.rglob("*.ipynb")) if nb_dir.is_dir() else []
    if len(nb_files) < 13:
        errors.append(f"예상 V2 노트북 수(최상위 5개 + shards 8개 = 13개) 미만입니다: {len(nb_files)}개")

    for nb_path in nb_files:
        rel_nb = nb_path.relative_to(nb_dir).as_posix()
        try:
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"노트북 JSON 파싱 실패 ({rel_nb}): {exc}")
            continue

        cells = nb.get("cells", [])
        if not cells:
            errors.append(f"빈 노트북입니다: {rel_nb}")
            continue

        meta_hashes = nb.get("metadata", {}).get("auditcell_v2_module_hashes")
        if not isinstance(meta_hashes, dict):
            errors.append(f"노트북에 모듈 동기화 해시 메타데이터가 없습니다: {rel_nb}")
        elif meta_hashes != pkg_hashes:
            errors.append(
                f"노트북 메타데이터 모듈 해시가 현재 auditcell_v2와 불일치합니다({rel_nb}): "
                "build_notebooks.py를 재실행하세요."
            )

        # 부트스트랩 셀의 실제 `_EMBEDDED_SOURCES` 바이트 해시 검증 (메타데이터 위조/드리프트 차단)
        emb_sources, exp_hashes = _extract_bootstrap_embedded_dicts(cells)
        if emb_sources is None:
            errors.append(f"노트북 부트스트랩 셀에서 _EMBEDDED_SOURCES를 찾을 수 없습니다: {rel_nb}")
        else:
            actual_emb_hashes = {
                fname: hashlib.sha256(content.encode("utf-8")).hexdigest()
                for fname, content in emb_sources.items()
            }
            if actual_emb_hashes != pkg_hashes:
                mismatched = sorted(
                    k for k in (set(actual_emb_hashes.keys()) | set(pkg_hashes.keys()))
                    if actual_emb_hashes.get(k) != pkg_hashes.get(k)
                )
                errors.append(
                    f"노트북 부트스트랩 _EMBEDDED_SOURCES 실제 바이트 해시 불일치({rel_nb}): {mismatched}"
                )
        if exp_hashes is None:
            errors.append(f"노트북 부트스트랩 셀에서 _EXPECTED_HASHES를 찾을 수 없습니다: {rel_nb}")
        elif exp_hashes != pkg_hashes:
            errors.append(f"노트북 부트스트랩 _EXPECTED_HASHES 불일치({rel_nb})")

        for c_idx, cell in enumerate(cells):
            if cell.get("cell_type") != "code":
                continue
            src = "".join(cell.get("source", []))
            cleaned = _strip_colab_magics(src)
            try:
                ast.parse(cleaned, filename=f"{rel_nb}#cell{c_idx}")
            except SyntaxError as exc:
                errors.append(f"노트북 코드 셀 구문 오류 ({rel_nb} cell {c_idx}): {exc}")

    return len(errors) == 0, errors


def verify_v2_manifest(manifest_path: Path) -> Tuple[bool, List[str]]:
    """NB0이 생성한 v2_experiment_manifest.json의 스키마·약물 수·변형 무결성을 검증합니다."""
    errors: List[str] = []
    if not manifest_path.is_file():
        return False, [f"매니페스트 파일이 없습니다: {manifest_path}"]

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("pinned_commit_sha") != PINNED_COMMIT_SHA:
        errors.append(f"커밋 SHA 불일치: {manifest.get('pinned_commit_sha')}")

    drugs = manifest.get("drugs", [])
    if not (25 <= len(drugs) <= 35):
        errors.append(f"선정 약물 수가 권장 범위(25-35)를 벗어났습니다: {len(drugs)}")

    expected_vars = list(SMILES_VARIANT_NAMES)
    for d in drugs:
        v_list = d.get("variants", [])
        v_names = [v.get("variant") for v in v_list]
        if v_names != expected_vars:
            errors.append(f"약물 '{d.get('drug')}' 변형 순서 불일치: {v_names}")
        for v in v_list:
            if v.get("variant_group") == "exact_isomer" and not v.get("roundtrip_verified"):
                errors.append(f"약물 '{d.get('drug')}' 변형 '{v.get('variant')}' 왕복 검증 미통과")

    k562_targets = manifest.get("k562_targets", [])
    if len(k562_targets) < 6:
        errors.append(f"K562 CRISPR 표적 수가 부족합니다(최소 6개): {len(k562_targets)}")

    return len(errors) == 0, errors


def verify_v2_full_results(
    artifacts_dir: Path,
    min_repurposing_cells: int = 100,
    tol: float = 1e-4,
    strict_complete: bool = True,
) -> Tuple[bool, List[str]]:
    """GPU 실험 완료 후 전체 산출물(SHA-256, 필수 파일, 행 수, 패리티 게이트, 전 실험 통계 재계산)을 Fail-Closed 검증합니다."""
    errors: List[str] = []

    # 1. V2 SHA-256 잠금 확인 (+ strict_complete 시 16개 핵심 아티팩트 + 8개 그림 = 24파일 강제)
    sums_v2 = artifacts_dir / "SHA256SUMS_V2.txt"
    if not sums_v2.is_file():
        errors.append(f"SHA256SUMS_V2.txt가 없습니다: {sums_v2}")
    else:
        checked, failures = verify_sha256_manifest(artifacts_dir, sums_v2)
        if failures:
            errors.extend(failures)
        elif checked == 0:
            errors.append("SHA256SUMS_V2.txt에 검증된 항목이 0건입니다.")
        if strict_complete:
            manifest_entries = set(_parse_sha256_manifest_entries(sums_v2))
            for req in REQUIRED_V2_ARTIFACTS:
                if not (artifacts_dir / req).is_file():
                    errors.append(f"필수 아티팩트 누락: {req}")
                if req not in manifest_entries:
                    errors.append(f"SHA256SUMS_V2.txt에 필수 아티팩트 미봉인: {req}")
            for req_fig in REQUIRED_V2_FIGURE_RELS:
                if not (artifacts_dir / req_fig).is_file():
                    errors.append(f"필수 출판 그림 누락: {req_fig}")
                if req_fig not in manifest_entries:
                    errors.append(f"SHA256SUMS_V2.txt에 필수 그림 미봉인: {req_fig}")

    # 2. 패리티 게이트 인증 확인 (bs=1 폴백 시에도 실제 대조 게이트 실측치 존재 강제)
    parity_path = artifacts_dir / "parity_gate.json"
    certified_bs: Optional[int] = None
    if not parity_path.is_file():
        errors.append(f"parity_gate.json이 없습니다: {parity_path}")
    else:
        parity = json.loads(parity_path.read_text(encoding="utf-8"))
        certified_bs = int(parity.get("certified_batch_size", 0))
        gate_rows = parity.get("gates", [])
        if certified_bs < 1:
            errors.append(f"유효하지 않은 certified_batch_size: {certified_bs}")
        elif certified_bs == 1:
            if not isinstance(gate_rows, list) or len(gate_rows) == 0:
                errors.append("certified_batch_size=1이지만 패리티 대조 실측치(gates)가 비어 있습니다.")
            else:
                for g in gate_rows:
                    if not isinstance(g, dict):
                        errors.append(f"certified_batch_size=1 패리티 게이트 항목 형식이 잘못되었습니다: {g}")
                        break
                    raw_np = g.get("n_probes")
                    raw_mr = g.get("mean_r_res")
                    try:
                        valid_np = (
                            raw_np is not None
                            and not isinstance(raw_np, bool)
                            and int(raw_np) >= 1
                        )
                        valid_mr = (
                            raw_mr is not None
                            and not isinstance(raw_mr, bool)
                            and math.isfinite(float(raw_mr))
                        )
                    except (TypeError, ValueError):
                        valid_np = False
                        valid_mr = False
                    if not (valid_np and valid_mr):
                        errors.append(f"certified_batch_size=1 패리티 게이트 실측치가 불완전합니다: {g}")
                        break
            if strict_complete:
                timings = parity.get("timings", {})
                raw_bs1_sec = timings.get("bs1_sec") if isinstance(timings, dict) else None
                try:
                    valid_bs1 = (
                        raw_bs1_sec is not None
                        and not isinstance(raw_bs1_sec, bool)
                        and math.isfinite(float(raw_bs1_sec))
                        and float(raw_bs1_sec) > 0.0
                    )
                except (TypeError, ValueError):
                    valid_bs1 = False
                if not valid_bs1:
                    errors.append("certified_batch_size=1이지만 parity_gate.json에 유효한 timings.bs1_sec 실측치가 없습니다.")
        else:
            matched = [g for g in gate_rows if int(g.get("batch_size", -1)) == certified_bs]
            if not matched or not matched[0].get("passed", False):
                errors.append(f"batch_size={certified_bs}가 패리티 게이트를 통과하지 못했습니다.")

    # 2.5 존재하는 모든 실험 JSONL의 손상 라인 0건 및 중복 run_key 0건 검증
    jsonl_row_counts: Dict[str, int] = {}
    for jsonl_path in sorted(artifacts_dir.glob("exp*.jsonl")):
        rows_j, corrupt_j, dups_j = _check_jsonl_strict(jsonl_path)
        jsonl_row_counts[jsonl_path.name] = len(rows_j)
        if corrupt_j > 0:
            errors.append(f"{jsonl_path.name}에 손상된 라인이 {corrupt_j}건 남아 있습니다(compact 필요).")
        if dups_j > 0:
            errors.append(f"{jsonl_path.name}에 중복 run_key가 {dups_j}건 남아 있습니다(compact 필요).")

    if strict_complete:
        expected_min_rows = {
            "exp1_ground_truth_tahoe.jsonl": 310,
            "exp2_smiles_audit.jsonl": 420,
            "exp2_smiles_stochastic.jsonl": 90,
            "exp3a_repurposing_n100.jsonl": 6 * int(min_repurposing_cells),
            "exp3b_k562_crispr.jsonl": 260,
            "exp4_quantization_15drugs.jsonl": 16,
        }
        for fname, min_rows in expected_min_rows.items():
            actual_rows = jsonl_row_counts.get(fname, 0)
            if actual_rows < min_rows:
                errors.append(f"{fname} 행 수 부족: {actual_rows} < {min_rows}")

    # 3. Exp 3A 재창출 원시 JSONL과 요약 통계 JSON 일치 재계산 (greedy + stochastic, p-value 상대오차 적용)
    repurp_jsonl = artifacts_dir / "exp3a_repurposing_n100.jsonl"
    verified_json = artifacts_dir / "auditcell_v2_verified_results.json"
    if not repurp_jsonl.is_file():
        errors.append(f"재창출 원시 JSONL이 없습니다: {repurp_jsonl}")
    if not verified_json.is_file():
        errors.append(f"요약 결과 JSON이 없습니다: {verified_json}")

    verified_doc: Dict[str, Any] = {}
    if repurp_jsonl.is_file() and verified_json.is_file():
        cp = AtomicJSONLCheckpointer(repurp_jsonl)
        completed = list(cp.load_completed().values())
        if cp.corrupt_line_count > 0:
            errors.append(f"재창출 JSONL에 손상된 라인이 {cp.corrupt_line_count}건 남아 있습니다(compact 필요).")
        greedy_rows = [r for r in completed if r.get("decode_mode", "greedy") == "greedy"]
        stoch_rows = [r for r in completed if r.get("decode_mode") == "temp0.7"]
        n_cells = len({r["cell_idx"] for r in greedy_rows if "cell_idx" in r})
        if n_cells < min_repurposing_cells:
            errors.append(f"재창출 세포 수가 기준 미만입니다: {n_cells} < {min_repurposing_cells}")

        verified_doc = json.loads(verified_json.read_text(encoding="utf-8"))
        if certified_bs is not None and "certified_batch_size" in verified_doc:
            if int(verified_doc["certified_batch_size"]) != certified_bs:
                errors.append(
                    f"certified_batch_size 불일치: parity_gate={certified_bs} vs verified_results={verified_doc['certified_batch_size']}"
                )

        # 가짜 UNKNOWN 단일군 층화 금지 검증
        strata_rows = verified_doc.get("exp3a_b2m_strata", [])
        if any(str(s.get("stratum", "")).upper() == "UNKNOWN" for s in strata_rows):
            errors.append("exp3a_b2m_strata에 가짜 단일군 'UNKNOWN' 층화가 포함되어 있습니다.")

        def _verify_battery(
            label_prefix: str,
            raw_rows: List[Dict[str, Any]],
            reported_rows: List[Dict[str, Any]],
            min_n_required: int,
        ) -> None:
            try:
                recomputed = run_hypothesis_battery(raw_rows, REPURPOSING_HYPOTHESIS_TESTS)
            except ValueError as exc:
                errors.append(f"{label_prefix} 통계 재계산 실패: {exc}")
                return
            for rec in recomputed:
                if int(rec["n"]) < min_n_required:
                    errors.append(
                        f"{label_prefix} 가설 검정 쌍 세포 수 부족({rec['comparison']} / {rec['metric']}): n={rec['n']} < {min_n_required}"
                    )
            if len(reported_rows) != len(recomputed):
                errors.append(f"{label_prefix} 보고된 통계 검정 행 수({len(reported_rows)}) != 재계산({len(recomputed)})")
                return
            for rep, rec in zip(reported_rows, recomputed):
                if rep.get("comparison") != rec["comparison"] or rep.get("metric") != rec["metric"]:
                    errors.append(
                        f"{label_prefix} 가설 행 순서/키 불일치: reported=({rep.get('comparison')}, {rep.get('metric')}) "
                        f"vs recomputed=({rec['comparison']}, {rec['metric']})"
                    )
                    continue
                for fld in ("delta_mean", "ci_low", "ci_high", "cohens_dz"):
                    if fld in rep and abs(float(rep[fld]) - float(rec[fld])) > tol:
                        errors.append(
                            f"{label_prefix} 통계 불일치({rec['comparison']} / {rec['metric']} / {fld}): "
                            f"reported={rep[fld]} vs recomputed={rec[fld]}"
                        )
                for cnt_fld in ("n", "n_neg", "n_pos", "n_zero"):
                    if cnt_fld in rep and int(rep[cnt_fld]) != int(rec[cnt_fld]):
                        errors.append(
                            f"{label_prefix} 카운트 불일치({rec['comparison']} / {rec['metric']} / {cnt_fld}): "
                            f"reported={rep[cnt_fld]} vs recomputed={rec[cnt_fld]}"
                        )
                if not _pvalue_close(float(rep["wilcoxon_p"]), float(rec["wilcoxon_p"])):
                    errors.append(
                        f"{label_prefix} Wilcoxon p 불일치({rec['comparison']} / {rec['metric']}): "
                        f"reported={rep['wilcoxon_p']} vs recomputed={rec['wilcoxon_p']}"
                    )
                if "bh_fdr" in rep and not _pvalue_close(float(rep["bh_fdr"]), float(rec["bh_fdr"])):
                    errors.append(
                        f"{label_prefix} BH-FDR 불일치({rec['comparison']} / {rec['metric']}): "
                        f"reported={rep['bh_fdr']} vs recomputed={rec['bh_fdr']}"
                    )

        _verify_battery("Exp3A(greedy)", greedy_rows, verified_doc.get("exp3a_stats", []), min_repurposing_cells)
        if strict_complete and len(stoch_rows) >= 12:
            _verify_battery("Exp3A(temp0.7)", stoch_rows, verified_doc.get("exp3a_stochastic_n10_stats", []), 10)

    # 4. strict_complete 시 Exp 1 / Exp 2 / Exp 3B / Exp 4 요약 독립 재계산 대조
    if strict_complete and verified_doc:
        # 4a. Exp 1 스코어카드 재계산 및 verified_results 교차 대조
        exp1_sc_path = artifacts_dir / "exp1_baseline_scorecard.json"
        if exp1_sc_path.is_file():
            exp1_sc = json.loads(exp1_sc_path.read_text(encoding="utf-8"))
            per_drug = exp1_sc.get("per_drug_pan_cell_line", [])
            if not exp1_sc.get("reference_cell_line"):
                errors.append("exp1_baseline_scorecard.json에 reference_cell_line이 없습니다.")
            if len(per_drug) < 25:
                errors.append(f"Exp 1 평가 약물 수 부족: {len(per_drug)}")
            else:
                def _check_exp1_win(
                    sc_key: str,
                    vr_key: str,
                    cand_m: str,
                    ref_m: str,
                    m_key: str,
                    label: str,
                ) -> None:
                    re_cmp = summarize_baseline_comparison(per_drug, cand_m, ref_m, m_key)
                    rep_cmp = exp1_sc.get(sc_key)
                    if not isinstance(rep_cmp, dict) or rep_cmp.get("delta_mean") is None:
                        errors.append(f"exp1_baseline_scorecard.json에 필수 비교 키 '{sc_key}'가 누락되었습니다.")
                    elif abs(float(rep_cmp["delta_mean"]) - float(re_cmp["delta_mean"])) > tol:
                        errors.append(
                            f"Exp 1 {label} delta_mean 불일치: reported={rep_cmp.get('delta_mean')} vs recomputed={re_cmp['delta_mean']}"
                        )
                    vr_cmp = verified_doc.get(vr_key)
                    if not isinstance(vr_cmp, dict) or vr_cmp.get("delta_mean") is None:
                        errors.append(f"auditcell_v2_verified_results.json에 필수 비교 키 '{vr_key}'가 누락되었습니다.")
                    elif abs(float(vr_cmp["delta_mean"]) - float(re_cmp["delta_mean"])) > tol:
                        errors.append(
                            f"verified_results {vr_key} delta_mean 불일치: reported={vr_cmp.get('delta_mean')} vs recomputed={re_cmp['delta_mean']}"
                        )

                _check_exp1_win(
                    "win_vehiclecal_vs_mean_delta_top50_r",
                    "exp1_win_vs_mean_delta",
                    "CellGemma_VehicleCal",
                    "Mean_Delta_Global",
                    "top50_pearson_r",
                    "VehicleCal vs MeanDelta",
                )
                _check_exp1_win(
                    "win_raw_vs_mean_delta_top50_r",
                    "exp1_win_raw_vs_mean_delta",
                    "CellGemma_Raw",
                    "Mean_Delta_Global",
                    "top50_pearson_r",
                    "Raw vs MeanDelta",
                )
                if not any("Mean_Delta_Global_Clipped" in d for d in per_drug):
                    errors.append("exp1_baseline_scorecard.json per_drug_pan_cell_line에 Mean_Delta_Global_Clipped 기준선이 없습니다.")
                else:
                    _check_exp1_win(
                        "win_raw_vs_mean_delta_clipped_top50_r",
                        "exp1_win_raw_vs_mean_delta_clipped",
                        "CellGemma_Raw",
                        "Mean_Delta_Global_Clipped",
                        "top50_pearson_r",
                        "Raw vs MeanDeltaClipped",
                    )
                _check_exp1_win(
                    "win_residual_strict_vs_mean_delta_top50_r",
                    "exp1_win_residual_strict_vs_mean_delta",
                    "CellGemma_Residual",
                    "Mean_Delta_Global",
                    "top50_pearson_r_strict",
                    "Residual(strict) vs MeanDelta",
                )

                # Exp 1 희소성 감사(sparsity_audit) 및 sign_violation_audit 검증
                sp_rep = exp1_sc.get("sparsity_audit")
                if not isinstance(sp_rep, dict):
                    errors.append("exp1_baseline_scorecard.json에 sparsity_audit 섹션이 없습니다.")
                else:
                    re_valid = sum(1 for d in per_drug if not d.get("CellGemma_Residual", {}).get("top50_is_constant_pred", True))
                    re_const = len(per_drug) - re_valid
                    re_slots = sum(int(d.get("CellGemma_Residual", {}).get("top50_n", 0)) for d in per_drug)
                    re_nz = sum(int(d.get("CellGemma_Residual", {}).get("top50_coverage_n", 0)) for d in per_drug)
                    if int(sp_rep.get("n_drugs_total", -1)) != len(per_drug):
                        errors.append(f"Exp 1 sparsity_audit.n_drugs_total 불일치: {sp_rep.get('n_drugs_total')} vs {len(per_drug)}")
                    if int(sp_rep.get("n_drugs_residual_valid_top50", -1)) != re_valid:
                        errors.append(f"Exp 1 sparsity_audit.n_drugs_residual_valid_top50 불일치: {sp_rep.get('n_drugs_residual_valid_top50')} vs {re_valid}")
                    if int(sp_rep.get("n_drugs_residual_constant_zero_top50", -1)) != re_const:
                        errors.append(f"Exp 1 sparsity_audit.n_drugs_residual_constant_zero_top50 불일치: {sp_rep.get('n_drugs_residual_constant_zero_top50')} vs {re_const}")
                    if int(sp_rep.get("top50_total_slots", -1)) != re_slots:
                        errors.append(f"Exp 1 sparsity_audit.top50_total_slots 불일치: {sp_rep.get('top50_total_slots')} vs {re_slots}")
                    if int(sp_rep.get("top50_decoded_nonzero_slots", -1)) != re_nz:
                        errors.append(f"Exp 1 sparsity_audit.top50_decoded_nonzero_slots 불일치: {sp_rep.get('top50_decoded_nonzero_slots')} vs {re_nz}")
                    if verified_doc.get("exp1_sparsity_audit") != sp_rep:
                        errors.append("verified_results.exp1_sparsity_audit가 exp1_baseline_scorecard.sparsity_audit와 불일치합니다.")

                # Exp 1 clamp_sign_sensitivity 스키마 및 clamp_false 재계산 대조
                cs1_rep = exp1_sc.get("clamp_sign_sensitivity")
                if not isinstance(cs1_rep, dict) or "clamp_false" not in cs1_rep or "clamp_true" not in cs1_rep:
                    errors.append("exp1_baseline_scorecard.json에 clamp_sign_sensitivity(clamp_false/clamp_true) 민감도표가 없습니다.")
                else:
                    re_cs1_false = summarize_exp1_clamp_sign_mode(per_drug)
                    rep_cf = cs1_rep.get("clamp_false", {})
                    rep_ct = cs1_rep.get("clamp_true", {})
                    for mode_lbl, mode_obj in (("clamp_false", rep_cf), ("clamp_true", rep_ct)):
                        if not isinstance(mode_obj, dict):
                            errors.append(f"Exp 1 clamp_sign_sensitivity.{mode_lbl} 형식이 잘못되었습니다.")
                            continue
                        for req_k in (
                            "mean_pearson_r",
                            "matched_nonconst_top50_residual_vs_mean_delta",
                            "top50_pooled_conditional_dir_acc",
                            "top50_drug_mean_conditional_dir_acc",
                        ):
                            if not isinstance(mode_obj.get(req_k), dict) or not mode_obj[req_k]:
                                errors.append(f"Exp 1 clamp_sign_sensitivity.{mode_lbl}.{req_k} 누락")
                    # clamp_false 수치를 per_drug_pan_cell_line 재계산 결과와 직접 대조
                    if isinstance(rep_cf.get("mean_pearson_r"), dict):
                        for mk in ("all_pearson_r", "sig_pearson_r", "top50_pearson_r", "top100_pearson_r"):
                            rec_m = re_cs1_false["mean_pearson_r"].get(mk, {})
                            rep_m = rep_cf["mean_pearson_r"].get(mk, {})
                            for pred_k, rec_v in rec_m.items():
                                if rec_v is not None:
                                    rep_v = rep_m.get(pred_k) if isinstance(rep_m, dict) else None
                                    if rep_v is None or abs(float(rep_v) - float(rec_v)) > tol:
                                        errors.append(
                                            f"Exp 1 clamp_false.{mk}.{pred_k} 불일치: reported={rep_v} vs recomputed={rec_v}"
                                        )
                    rep_pool = rep_cf.get("top50_pooled_conditional_dir_acc", {})
                    rec_pool = re_cs1_false["top50_pooled_conditional_dir_acc"]
                    if isinstance(rep_pool, dict):
                        for ck in ("correct_slots", "decoded_nonzero_slots", "total_slots"):
                            if int(rep_pool.get(ck, -1)) != int(rec_pool[ck]):
                                errors.append(f"Exp 1 clamp_false.top50_pooled_conditional_dir_acc.{ck} 불일치: {rep_pool.get(ck)} vs {rec_pool[ck]}")
                    if verified_doc.get("exp1_clamp_sign_sensitivity") != cs1_rep:
                        errors.append("verified_results.exp1_clamp_sign_sensitivity가 exp1_baseline_scorecard와 불일치합니다.")

        # 4b. Exp 2 약물 단위 추론(전체 300행 + 고유 278행 중복 제거 + 방향족 층화) 재계산 대조
        exp2_csv = artifacts_dir / "exp2_smiles_summary.csv"
        exp2_bpe = artifacts_dir / "exp2_bpe_root_cause.json"
        if exp2_csv.is_file() and exp2_bpe.is_file():
            with open(exp2_csv, "r", encoding="utf-8", newline="") as f:
                csv_rows = list(csv.DictReader(f))
            bpe_doc = json.loads(exp2_bpe.read_text(encoding="utf-8"))
            drug_inf_rep = bpe_doc.get("drug_level_inference")
            if not isinstance(drug_inf_rep, dict):
                errors.append("exp2_bpe_root_cause.json에 약물 단위 추론(drug_level_inference) 섹션이 없습니다.")
            else:
                drug_inf_rec = analyze_bpe_drug_level(
                    csv_rows,
                    distance_cols=("bpe_norm_lev", "bpe_multiset_jaccard", "char_norm_lev"),
                    target_cols=("collapse_1_minus_r_res",),
                )
                for key_d, rec_d in drug_inf_rec.items():
                    rep_d = drug_inf_rep.get(key_d, {})
                    if int(rep_d.get("n_drugs", -1)) != int(rec_d["n_drugs"]):
                        errors.append(f"Exp 2 drug_level n_drugs 불일치({key_d}): {rep_d.get('n_drugs')} vs {rec_d['n_drugs']}")
                    rec_rho = rec_d.get("spearman_rho")
                    rep_rho = rep_d.get("spearman_rho")
                    if rec_rho is None:
                        errors.append(f"Exp 2 drug_level 유효 약물 수 부족({key_d}): n_drugs={rec_d.get('n_drugs')}")
                    elif rep_rho is None or abs(float(rep_rho) - float(rec_rho)) > tol:
                        errors.append(f"Exp 2 drug_level rho 불일치({key_d}): {rep_rho} vs {rec_rho}")
                    rec_p = rec_d.get("perm_p_two_sided")
                    rep_p = rep_d.get("perm_p_two_sided")
                    if rec_p is not None and (rep_p is None or not _pvalue_close(float(rep_p), float(rec_p), rel_tol=1e-2)):
                        errors.append(f"Exp 2 drug_level perm_p 불일치({key_d}): {rep_p} vs {rec_p}")

            # 고유 중복 제거(278행) 약물 단위 추론 재계산 대조
            drug_inf_uniq_rep = bpe_doc.get("drug_level_inference_unique")
            if not isinstance(drug_inf_uniq_rep, dict):
                errors.append("exp2_bpe_root_cause.json에 고유 중복 제거 추론(drug_level_inference_unique) 섹션이 없습니다.")
            else:
                smiles_lookup: Dict[Tuple[Any, ...], str] = {}
                exp2_jsonl_path = artifacts_dir / "exp2_smiles_audit.jsonl"
                if exp2_jsonl_path.is_file():
                    for r2 in AtomicJSONLCheckpointer(exp2_jsonl_path).load_completed().values():
                        if "drug" in r2 and "cell_idx" in r2 and "variant" in r2 and "smiles" in r2:
                            smiles_lookup[(str(r2["drug"]), int(r2["cell_idx"]), str(r2["variant"]))] = str(r2["smiles"])
                dedup_rows = deduplicate_exp2_rows(csv_rows, smiles_map=smiles_lookup)
                uniq_rec = analyze_bpe_drug_level(
                    dedup_rows,
                    distance_cols=("bpe_norm_lev", "bpe_multiset_jaccard", "char_norm_lev"),
                    target_cols=("collapse_1_minus_r_res",),
                )
                for key_d, rec_d in uniq_rec.items():
                    rep_d = drug_inf_uniq_rep.get(key_d, {})
                    if int(rep_d.get("n_rows", -1)) != int(rec_d["n_rows"]):
                        errors.append(f"Exp 2 unique n_rows 불일치({key_d}): {rep_d.get('n_rows')} vs {rec_d['n_rows']}")
                    if int(rep_d.get("n_drugs", -1)) != int(rec_d["n_drugs"]):
                        errors.append(f"Exp 2 unique n_drugs 불일치({key_d}): {rep_d.get('n_drugs')} vs {rec_d['n_drugs']}")
                    rec_rho = rec_d.get("spearman_rho")
                    rep_rho = rep_d.get("spearman_rho")
                    if rec_rho is None:
                        errors.append(f"Exp 2 unique 유효 약물 수 부족({key_d}): n_drugs={rec_d.get('n_drugs')}")
                    elif rep_rho is None or abs(float(rep_rho) - float(rec_rho)) > tol:
                        errors.append(f"Exp 2 unique rho 불일치({key_d}): {rep_rho} vs {rec_rho}")
                    rec_p = rec_d.get("perm_p_two_sided")
                    rep_p = rep_d.get("perm_p_two_sided")
                    if rec_p is not None and (rep_p is None or not _pvalue_close(float(rep_p), float(rec_p), rel_tol=1e-2)):
                        errors.append(f"Exp 2 unique perm_p 불일치({key_d}): {rep_p} vs {rec_p}")

            arom_rep = bpe_doc.get("aromatic_stratification")
            if not isinstance(arom_rep, dict) or "aromatic" not in arom_rep or "non_aromatic" not in arom_rep:
                errors.append("exp2_bpe_root_cause.json에 방향족/비방향족 층화 요약(aromatic_stratification)이 없습니다.")
            else:
                man_path_ar = artifacts_dir / "v2_experiment_manifest.json"
                if man_path_ar.is_file():
                    man_ar = json.loads(man_path_ar.read_text(encoding="utf-8"))
                    arom_drugs = [d["drug"] for d in man_ar.get("drugs", []) if d.get("has_aromatic_bonds")]
                    nonarom_drugs = [d["drug"] for d in man_ar.get("drugs", []) if not d.get("has_aromatic_bonds")]
                    arom_rec = summarize_exp2_aromatic_stratification(csv_rows, arom_drugs, nonarom_drugs)
                    for st_key in ("aromatic", "non_aromatic"):
                        rep_s = arom_rep.get(st_key, {})
                        rec_s = arom_rec.get(st_key, {})
                        if int(rep_s.get("n_drugs", -1)) != int(rec_s["n_drugs"]) or int(rep_s.get("n_rows", -1)) != int(rec_s["n_rows"]):
                            errors.append(
                                f"Exp 2 aromatic_stratification.{st_key} 카운트 불일치: "
                                f"reported=({rep_s.get('n_drugs')},{rep_s.get('n_rows')}) vs recomputed=({rec_s['n_drugs']},{rec_s['n_rows']})"
                            )
                        rep_vm = rep_s.get("variant_means", {})
                        for vname, rec_m in rec_s.get("variant_means", {}).items():
                            cur_m = rep_vm.get(vname, {}) if isinstance(rep_vm, dict) else {}
                            for mcol in ("r_res", "bpe_norm_lev"):
                                if mcol in rec_m:
                                    rv = cur_m.get(mcol)
                                    if rv is None or abs(float(rv) - float(rec_m[mcol])) > tol:
                                        errors.append(
                                            f"Exp 2 aromatic_stratification.{st_key}.{vname}.{mcol} 불일치: reported={rv} vs recomputed={rec_m[mcol]}"
                                        )
                    if verified_doc.get("exp2_aromatic_stratification") != arom_rep:
                        errors.append("verified_results.exp2_aromatic_stratification가 exp2_bpe_root_cause.json과 불일치합니다.")

        # 4c. Exp 3A B2M 발화율, 전 6개 JSONL 2048 상한 도달률, bs=1 결정성, clamp_sign 민감도표 대조
        if repurp_jsonl.is_file():
            re_b2m_fire = compute_b2m_firing_by_cond(greedy_rows)
            rep_b2m_fire = verified_doc.get("exp3a_b2m_firing_by_cond")
            if not isinstance(rep_b2m_fire, dict):
                errors.append("auditcell_v2_verified_results.json에 exp3a_b2m_firing_by_cond가 없습니다.")
            else:
                for cname, rec_f in re_b2m_fire.items():
                    rf = rep_b2m_fire.get(cname, {})
                    if int(rf.get("n_fired", -1)) != int(rec_f["n_fired"]) or int(rf.get("n_total", -1)) != int(rec_f["n_total"]):
                        errors.append(
                            f"Exp 3A b2m_firing_by_cond 불일치({cname}): reported={rf} vs recomputed={rec_f}"
                        )

        re_caps = compute_token_cap_hit_rates(artifacts_dir)
        rep_caps = verified_doc.get("token_cap_2048_hit_rates")
        if not isinstance(rep_caps, dict):
            errors.append("auditcell_v2_verified_results.json에 token_cap_2048_hit_rates가 없습니다.")
        else:
            for cap_key in ("exp1_tahoe", "exp2_greedy", "exp2_stoch", "exp3a_greedy", "exp3a_stoch", "exp3b_k562", "exp4_4bit"):
                if cap_key not in re_caps:
                    errors.append(f"원시 JSONL에서 token_cap_2048_hit_rates '{cap_key}'를 재계산할 수 없습니다(토큰 수 컬럼 누락).")
                    continue
                rc_rep = rep_caps.get(cap_key)
                if not isinstance(rc_rep, dict):
                    errors.append(f"token_cap_2048_hit_rates에 필수 키 '{cap_key}'가 누락되었습니다.")
                elif int(rc_rep.get("n_cap", -1)) != int(re_caps[cap_key]["n_cap"]) or int(rc_rep.get("n_total", -1)) != int(re_caps[cap_key]["n_total"]):
                    errors.append(
                        f"token_cap_2048_hit_rates 불일치({cap_key}): reported={rc_rep} vs recomputed={re_caps[cap_key]}"
                    )

        # bs=1 독립 중복 쌍 결정성 감사 검증 (총합 + breakdown 세부 항목 대조)
        man_path_v = artifacts_dir / "v2_experiment_manifest.json"
        exp1_j_v = artifacts_dir / "exp1_ground_truth_tahoe.jsonl"
        exp2_j_v = artifacts_dir / "exp2_smiles_audit.jsonl"
        exp1_loaded_map: Dict[str, Dict[str, Any]] = {}
        if exp1_j_v.is_file():
            exp1_loaded_map = AtomicJSONLCheckpointer(exp1_j_v).load_completed()
        if man_path_v.is_file() and exp1_j_v.is_file() and exp2_j_v.is_file():
            man_v = json.loads(man_path_v.read_text(encoding="utf-8"))
            re_det = audit_bs1_determinism(
                exp1_loaded_map,
                AtomicJSONLCheckpointer(exp2_j_v).load_completed(),
                man_v.get("drugs", []),
            )
            rep_det = verified_doc.get("bs1_determinism_audit")
            if not isinstance(rep_det, dict):
                errors.append("auditcell_v2_verified_results.json에 bs1_determinism_audit이 없습니다.")
            elif (
                int(rep_det.get("n_pairs", -1)) != int(re_det["n_pairs"])
                or int(rep_det.get("n_exact_byte_matches", -1)) != int(re_det["n_exact_byte_matches"])
                or rep_det.get("breakdown") != re_det["breakdown"]
            ):
                errors.append(f"bs1_determinism_audit 불일치: reported={rep_det} vs recomputed={re_det}")

        # Exp 1 & Exp 3A clamp_sign 민감도표 스키마 + clamp_false 원시 데이터 교차 재계산 검증
        if not isinstance(verified_doc.get("exp1_clamp_sign_sensitivity"), dict) or not verified_doc["exp1_clamp_sign_sensitivity"]:
            errors.append("auditcell_v2_verified_results.json에 exp1_clamp_sign_sensitivity가 없습니다.")

        cs3a = verified_doc.get("exp3a_clamp_sign_sensitivity")
        if not isinstance(cs3a, dict) or not cs3a:
            errors.append("auditcell_v2_verified_results.json에 exp3a_clamp_sign_sensitivity가 없습니다.")
        else:
            for req_sec in ("n100_greedy", "c0_c9_greedy", "c0_c9_temp07", "sign_violation_audit_greedy"):
                if not isinstance(cs3a.get(req_sec), dict) or not cs3a[req_sec]:
                    errors.append(f"exp3a_clamp_sign_sensitivity에 필수 섹션 '{req_sec}'가 없습니다.")
            for stat_sec in ("n100_greedy", "c0_c9_greedy", "c0_c9_temp07"):
                sec_obj = cs3a.get(stat_sec, {})
                if isinstance(sec_obj, dict):
                    ct_rows = sec_obj.get("clamp_true_stats")
                    if not isinstance(ct_rows, list) or len(ct_rows) != len(REPURPOSING_HYPOTHESIS_TESTS):
                        errors.append(f"exp3a_clamp_sign_sensitivity.{stat_sec}.clamp_true_stats 가설 행 수 불일치")
                    else:
                        min_n_ct = min_repurposing_cells if stat_sec == "n100_greedy" else 10
                        for row_ct, (exp_a, exp_b, exp_m, _) in zip(ct_rows, REPURPOSING_HYPOTHESIS_TESTS):
                            if not isinstance(row_ct, dict):
                                errors.append(f"exp3a_clamp_sign_sensitivity.{stat_sec}.clamp_true_stats 행 형식이 잘못되었습니다.")
                                break
                            if (
                                row_ct.get("cond_a") != exp_a
                                or row_ct.get("cond_b") != exp_b
                                or row_ct.get("metric") != exp_m
                            ):
                                errors.append(
                                    f"exp3a_clamp_sign_sensitivity.{stat_sec}.clamp_true_stats 가설 키 불일치: "
                                    f"({row_ct.get('cond_a')}, {row_ct.get('cond_b')}, {row_ct.get('metric')}) vs ({exp_a}, {exp_b}, {exp_m})"
                                )
                                break
                            n_ct = _safe_int(row_ct.get("n"))
                            dm_ct = _safe_float(row_ct.get("delta_mean"))
                            wp_ct = _safe_float(row_ct.get("wilcoxon_p"))
                            fdr_ct = _safe_float(row_ct.get("bh_fdr"))
                            if (
                                n_ct is None
                                or n_ct < min_n_ct
                                or dm_ct is None
                                or wp_ct is None
                                or not (0.0 <= wp_ct <= 1.0)
                                or fdr_ct is None
                                or not (0.0 <= fdr_ct <= 1.0)
                            ):
                                errors.append(
                                    f"exp3a_clamp_sign_sensitivity.{stat_sec}.clamp_true_stats 수치 불완전({exp_a} vs {exp_b} / {exp_m})"
                                )
                                break
                    bcm = sec_obj.get("by_condition_means", {})
                    if not isinstance(bcm, dict) or not bcm.get("clamp_false") or not bcm.get("clamp_true"):
                        errors.append(f"exp3a_clamp_sign_sensitivity.{stat_sec}.by_condition_means 누락")
            if repurp_jsonl.is_file():
                if isinstance(cs3a.get("n100_greedy"), dict):
                    _verify_battery(
                        "Exp3A(clamp_false_n100)",
                        greedy_rows,
                        cs3a["n100_greedy"].get("clamp_false_stats", []),
                        min_repurposing_cells,
                    )
                if len(stoch_rows) >= 12 and isinstance(cs3a.get("c0_c9_temp07"), dict):
                    _verify_battery(
                        "Exp3A(clamp_false_temp0.7)",
                        stoch_rows,
                        cs3a["c0_c9_temp07"].get("clamp_false_stats", []),
                        10,
                    )
                stoch_cset = {int(r["cell_idx"]) for r in stoch_rows if "cell_idx" in r}
                greedy_m10 = [r for r in greedy_rows if int(r.get("cell_idx", -1)) in stoch_cset]
                if len(greedy_m10) >= 12 and isinstance(cs3a.get("c0_c9_greedy"), dict):
                    _verify_battery(
                        "Exp3A(clamp_false_c0_c9_greedy)",
                        greedy_m10,
                        cs3a["c0_c9_greedy"].get("clamp_false_stats", []),
                        10,
                    )

        # 4c-2. 디코더 가중치 기반 봉인 산출물(decoder_crosscheck_audit) 스키마 및 교차 정합성 검증
        dca = verified_doc.get("decoder_crosscheck_audit")
        if not isinstance(dca, dict) or not dca:
            errors.append("auditcell_v2_verified_results.json에 decoder_crosscheck_audit이 없습니다.")
        else:
            rpa = dca.get("reconstruction_parity_audit")
            if not isinstance(rpa, dict):
                errors.append("decoder_crosscheck_audit.reconstruction_parity_audit가 없습니다.")
            else:
                e1_checked = _safe_int(rpa.get("exp1_n_rows_checked"))
                if exp1_loaded_map and (e1_checked is None or e1_checked != len(exp1_loaded_map)):
                    errors.append(
                        f"decoder_crosscheck_audit.exp1_n_rows_checked 불일치: "
                        f"{rpa.get('exp1_n_rows_checked')} vs {len(exp1_loaded_map)}"
                    )
                e1_mm = _safe_int(rpa.get("exp1_token_or_sv_mismatches"))
                if e1_mm is None or e1_mm != 0:
                    errors.append(
                        f"decoder_crosscheck_audit.exp1_token_or_sv_mismatches가 0이 아닙니다: "
                        f"{rpa.get('exp1_token_or_sv_mismatches')}"
                    )
                e3_checked = _safe_int(rpa.get("exp3a_n_rows_checked"))
                if repurp_jsonl.is_file() and (e3_checked is None or e3_checked != len(completed)):
                    errors.append(
                        f"decoder_crosscheck_audit.exp3a_n_rows_checked 불일치: "
                        f"{rpa.get('exp3a_n_rows_checked')} vs {len(completed)}"
                    )
                max_diff_3a = _safe_float(rpa.get("exp3a_score_max_abs_diff"))
                if max_diff_3a is None or max_diff_3a < 0.0 or max_diff_3a > 1e-5:
                    errors.append(
                        f"decoder_crosscheck_audit.exp3a_score_max_abs_diff 범위 초과: {rpa.get('exp3a_score_max_abs_diff')}"
                    )
            if exp1_sc_path.is_file():
                dca_sv = dca.get("exp1_sign_violation_audit")
                sc_sv = exp1_sc.get("sign_violation_audit")
                if not isinstance(dca_sv, dict) or not dca_sv or dca_sv != sc_sv:
                    errors.append(
                        "decoder_crosscheck_audit.exp1_sign_violation_audit가 exp1_baseline_scorecard와 불일치합니다."
                    )
            e2_stoch_path = artifacts_dir / "exp2_stochastic_summary.json"
            if e2_stoch_path.is_file():
                e2_stoch_doc = json.loads(e2_stoch_path.read_text(encoding="utf-8"))
                dca_e2s = dca.get("exp2_stochastic_residual_r")
                if not isinstance(dca_e2s, dict):
                    errors.append("decoder_crosscheck_audit.exp2_stochastic_residual_r가 없습니다.")
                else:
                    for sk in (
                        "within_tahoe_orig_3seed_mean_r_res",
                        "cross_tahoe_vs_kek_mean_r_res",
                        "cross_tahoe_vs_rand1_mean_r_res",
                    ):
                        if sk in e2_stoch_doc:
                            dca_v = _safe_float(dca_e2s.get(sk))
                            doc_v = _safe_float(e2_stoch_doc.get(sk))
                            if dca_v is None or doc_v is None or abs(dca_v - doc_v) > tol:
                                errors.append(
                                    f"decoder_crosscheck_audit.exp2_stochastic_residual_r.{sk} 불일치: "
                                    f"{dca_e2s.get(sk)} vs {e2_stoch_doc[sk]}"
                                )
            cele_cmp = dca.get("exp1_vs_exp3a_celecoxib_c0_c9")
            cele_n = _safe_int(cele_cmp.get("n_cells")) if isinstance(cele_cmp, dict) else None
            cele_r = _safe_float(cele_cmp.get("mean_r_res")) if isinstance(cele_cmp, dict) else None
            cele_em = _safe_int(cele_cmp.get("n_exact_byte_matches")) if isinstance(cele_cmp, dict) else None
            if (
                not isinstance(cele_cmp, dict)
                or cele_n is None
                or cele_n < 1
                or cele_r is None
                or cele_em is None
                or cele_em < 0
            ):
                errors.append("decoder_crosscheck_audit.exp1_vs_exp3a_celecoxib_c0_c9가 불완전합니다.")

        # 4d. Exp 3B K562 regime 평균 재계산 대조
        exp3b_jsonl = artifacts_dir / "exp3b_k562_crispr.jsonl"
        exp3b_sum = artifacts_dir / "exp3b_k562_summary.json"
        if exp3b_jsonl.is_file() and exp3b_sum.is_file():
            rows_3b, _, _ = _check_jsonl_strict(exp3b_jsonl)
            sum_3b = json.loads(exp3b_sum.read_text(encoding="utf-8"))
            if int(sum_3b.get("n_runs", -1)) != len(rows_3b):
                errors.append(f"Exp 3B n_runs 불일치: reported={sum_3b.get('n_runs')} vs actual={len(rows_3b)}")
            by_grp: Dict[str, List[Dict[str, Any]]] = {}
            for r in rows_3b:
                by_grp.setdefault(str(r.get("cond_group", "")), []).append(r)
            for grp, g_rows in by_grp.items():
                rep_g = sum_3b.get("regime_means", {}).get(grp, {})
                if rep_g and "l2_vs_md" in rep_g:
                    rec_l2 = round(float(np.mean([float(x["l2_vs_md"]) for x in g_rows])), 4)
                    if abs(float(rep_g["l2_vs_md"]) - rec_l2) > tol:
                        errors.append(f"Exp 3B {grp} l2_vs_md 불일치: reported={rep_g['l2_vs_md']} vs recomputed={rec_l2}")

        # 4e. Exp 4 4-bit 양자화 요약(r_res, sign_flip, GT 동률, 2048 상한 도달) 재계산 대조
        exp4_jsonl = artifacts_dir / "exp4_quantization_15drugs.jsonl"
        if exp4_jsonl.is_file():
            rows_4, _, _ = _check_jsonl_strict(exp4_jsonl)
            drugs_4 = [r for r in rows_4 if r.get("drug") != "DMSO"]
            rep_q = verified_doc.get("exp4_quantization_summary", {})
            if int(rep_q.get("n_drugs", -1)) != len(drugs_4):
                errors.append(f"Exp 4 n_drugs 불일치: reported={rep_q.get('n_drugs')} vs actual={len(drugs_4)}")
            if drugs_4 and rep_q.get("mean_r_res") is not None:
                rec_r4 = round(float(np.mean([float(r["r_res_bf16_vs_4bit"]) for r in drugs_4])), 4)
                if abs(float(rep_q["mean_r_res"]) - rec_r4) > tol:
                    errors.append(f"Exp 4 mean_r_res 불일치: reported={rep_q['mean_r_res']} vs recomputed={rec_r4}")
            if drugs_4 and rep_q.get("max_sign_flip_pct") is not None:
                rec_fl = round(float(np.max([float(r["sign_flip_pct"]) for r in drugs_4])), 3)
                if abs(float(rep_q["max_sign_flip_pct"]) - rec_fl) > tol:
                    errors.append(f"Exp 4 max_sign_flip_pct 불일치: reported={rep_q['max_sign_flip_pct']} vs recomputed={rec_fl}")
            rec_gt_ties = sum(
                1 for q in drugs_4
                if q.get("gt_top50_r_bf16") is not None and q.get("gt_top50_r_4bit") is not None
                and abs(float(q["gt_top50_r_bf16"]) - float(q["gt_top50_r_4bit"])) < 1e-12
            )
            rec_cap_4bit = sum(1 for q in drugs_4 if int(q.get("n_gen_tokens_4bit", 0) or 0) >= DEFAULT_MAX_NEW_TOKENS)
            rec_cap_bf16 = sum(
                1 for q in drugs_4
                if f"EXP1|{q.get('drug')}|C4|bf16_greedy" in exp1_loaded_map
                and int(exp1_loaded_map[f"EXP1|{q.get('drug')}|C4|bf16_greedy"].get("n_gen_tokens", 0) or 0) >= DEFAULT_MAX_NEW_TOKENS
            )
            if int(rep_q.get("n_gt_top50_ties", -1)) != rec_gt_ties:
                errors.append(f"Exp 4 n_gt_top50_ties 불일치: reported={rep_q.get('n_gt_top50_ties')} vs recomputed={rec_gt_ties}")
            if int(rep_q.get("n_cap_2048_4bit", -1)) != rec_cap_4bit:
                errors.append(f"Exp 4 n_cap_2048_4bit 불일치: reported={rep_q.get('n_cap_2048_4bit')} vs recomputed={rec_cap_4bit}")
            if exp1_loaded_map and int(rep_q.get("n_cap_2048_bf16", -1)) != rec_cap_bf16:
                errors.append(f"Exp 4 n_cap_2048_bf16 불일치: reported={rep_q.get('n_cap_2048_bf16')} vs recomputed={rec_cap_bf16}")

    return len(errors) == 0, errors
