#!/usr/bin/env python3
"""AuditCell V2 턴키 Google Colab 노트북(NB0-NB4) 생성 및 모듈 동기화 스크립트.

단일 진실 공급원(`v2/auditcell_v2/*.py`)의 내용을 읽어 각 노트북의 부트스트랩 셀에
투명하게 동기화하고, SHA-256 해시 메타데이터를 기록해 드리프트를 원천 차단합니다.
"""

import json
from pathlib import Path
import sys
from typing import Any, Dict, List

V2_ROOT = Path(__file__).resolve().parent
PKG_DIR = V2_ROOT / "auditcell_v2"
NB_DIR = V2_ROOT / "notebooks"

if str(V2_ROOT) not in sys.path:
    sys.path.insert(0, str(V2_ROOT))

from auditcell_v2.checkpoint import sha256_file  # noqa: E402


def _lines(src: str) -> List[str]:
    """Jupyter nbformat 4 표준에 맞춰 줄바꿈 포함 문자열 리스트로 변환합니다."""
    raw = src.lstrip("\n")
    if not raw.endswith("\n"):
        raw += "\n"
    return [line + "\n" for line in raw.splitlines()]


def _md_cell(text: str) -> Dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": _lines(text),
    }


def _code_cell(code: str) -> Dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(code),
    }


def _collect_pkg_sources() -> tuple[Dict[str, str], Dict[str, str]]:
    """v2/auditcell_v2/*.py 파일 내용과 SHA-256 해시를 결정론적 순서로 수집합니다."""
    sources: Dict[str, str] = {}
    hashes: Dict[str, str] = {}
    for py_path in sorted(PKG_DIR.glob("*.py")):
        sources[py_path.name] = py_path.read_text(encoding="utf-8")
        hashes[py_path.name] = sha256_file(py_path)
    return sources, hashes


def _build_bootstrap_cell(pkg_sources: Dict[str, str], pkg_hashes: Dict[str, str]) -> str:
    """Colab에서 auditcell_v2 패키지를 자동 동기화·검증하고 Drive 경로를 설정하는 공통 셀."""
    sources_literal = json.dumps(pkg_sources, ensure_ascii=False, indent=2)
    hashes_literal = json.dumps(pkg_hashes, ensure_ascii=False, indent=2)
    return f'''# ============================================================
# [공통 부트스트랩] Google Drive 마운트 + auditcell_v2 모듈 자동 동기화
# ============================================================
import hashlib
import json
import os
from pathlib import Path
import sys

DRIVE_ROOT = "/content/drive/MyDrive/AuditCell_V2"
AUTO_UNASSIGN = True  # GPU 노트북 완료 시 컴퓨팅 유닛 절약을 위해 런타임 자동 해제

IN_COLAB = False
try:
    from google.colab import drive
    IN_COLAB = True
    drive.mount("/content/drive")
    WORK_ROOT = Path(DRIVE_ROOT)
except Exception:
    WORK_ROOT = Path("./auditcell_v2_work").resolve()

ARTIFACTS_DIR = WORK_ROOT / "artifacts"
FIGURES_DIR = WORK_ROOT / "figures"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

PKG_ROOT = Path("/content/auditcell_v2_pkg") if IN_COLAB else (WORK_ROOT / "pkg")
PKG_DIR = PKG_ROOT / "auditcell_v2"
PKG_DIR.mkdir(parents=True, exist_ok=True)

_EMBEDDED_SOURCES = {sources_literal}
_EXPECTED_HASHES = {hashes_literal}

for fname, content in _EMBEDDED_SOURCES.items():
    fpath = PKG_DIR / fname
    need_write = True
    if fpath.is_file():
        actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if actual == _EXPECTED_HASHES[fname]:
            need_write = False
    if need_write:
        fpath.write_text(content, encoding="utf-8", newline="\\n")

if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

import auditcell_v2 as ac2
print(f"[OK] auditcell_v2 동기화 완료 ({{len(_EMBEDDED_SOURCES)}}개 모듈) | 저장 경로: {{ARTIFACTS_DIR}}")
'''


def _build_unassign_cell() -> str:
    return '''# ============================================================
# [런타임 자동 해제] 컴퓨팅 유닛 보호 (AUTO_UNASSIGN=True일 때만 동작)
# ============================================================
import sys
import time

sys.stdout.flush()
time.sleep(3)
if AUTO_UNASSIGN and IN_COLAB:
    print("▶ 모든 작업 완료! 컴퓨팅 유닛 절약을 위해 런타임을 자동 해제합니다.")
    try:
        from google.colab import runtime
        runtime.unassign()
    except Exception as exc:
        print("자동 해제 생략:", exc)
else:
    print("▶ 실행 완료 (런타임 자동 해제 비활성화).")
'''


def build_nb0(pkg_sources: Dict[str, str], pkg_hashes: Dict[str, str]) -> Dict[str, Any]:
    """NB0: 매니페스트 및 Tahoe-100M / Replogle K562 습식 정답 캐시 구축 (CPU, 0 CU)."""
    cells = [
        _md_cell("""# AuditCell V2 - NB0: 실험 매니페스트 및 습식(Wet-lab) 정답 캐시 구축

- **권장 런타임**: CPU (GPU 불필요, **0 CU**, 약 3-5분)
- **수행 작업**:
  1. `google/cellgemma-e4b` (커밋 `6212145e`) `controls_sample.json`, `kg_sentences.json`, 토크나이저, 디코더 `mean_delta_global.json` 해시 검증 로드
  2. `tahoebio/Tahoe-100M` `drug_metadata`, `cell_line_metadata`, `pseudobulk_differential_expression/*.parquet` 로드
  3. 습식 정답과 교차하는 **화학적 다양성 30종 약물** 자동 선정 + **7종 SMILES 변형**(RDKit 왕복 검증) + **Gemma BPE 토큰 거리** 사전 산출
  4. `v2_experiment_manifest.json`, `tahoe_pseudobulk_gt.json`, `k562_replogle_gt.json` 원자적 저장 및 Fail-Closed 검증"""),
        _code_cell(_build_bootstrap_cell(pkg_sources, pkg_hashes)),
        _code_cell('''!pip install -q -U huggingface_hub pyarrow pandas rdkit transformers safetensors
'''),
        _code_cell('''# ============================================================
# [NB0-1] CellGemma 고정 자산 로드 + controls_sample 해시 검증
# ============================================================
import json
from pathlib import Path
import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoTokenizer

from auditcell_v2.checkpoint import atomic_write_json, sha256_file
from auditcell_v2.config import (
    CONTROLS_SHA256_PREFIX,
    CORE_V1_DRUGS,
    K562_PRIORITY_TARGETS,
    MODEL_ID,
    PINNED_COMMIT_SHA,
    REPLOGLE_HF_DATASET_ID,
    TAHOE_DATASET_ID,
)
from auditcell_v2.ground_truth import (
    build_cell_line_alias_map,
    normalize_concentration_str,
    resolve_column_map,
    select_drug_concentration,
)
from auditcell_v2.prompts import extract_cell_line_label
from auditcell_v2.smiles_audit import (
    build_seven_smiles_variants,
    compute_token_distance_metrics,
    select_diverse_drugs_greedy,
)
from auditcell_v2.verifier import verify_v2_manifest

def hf_load_json(filename: str):
    local_path = hf_hub_download(MODEL_ID, filename, revision=PINNED_COMMIT_SHA)
    digest = sha256_file(local_path)
    with open(local_path, "r", encoding="utf-8") as f:
        return json.load(f), digest

controls_all, controls_sha = hf_load_json("controls_sample.json")
assert controls_sha.startswith(CONTROLS_SHA256_PREFIX), (
    f"controls_sample.json SHA-256 불일치: {controls_sha}"
)
kg_sentences, kg_sha = hf_load_json("kg_sentences.json")
tahoe_md, tahoe_md_sha = hf_load_json("decoders/tahoe/mean_delta_global.json")
k562_md, k562_md_sha = hf_load_json("decoders/k562/mean_delta_global.json")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=PINNED_COMMIT_SHA)

tahoe_genes = [str(g).upper() for g in controls_all["tahoe"]["genes"]]
tahoe_gene_set = set(tahoe_genes)
k562_genes = [str(g).upper() for g in controls_all["k562"]["genes"]]
k562_gene_set = set(k562_genes)

tahoe_cells_meta = []
for idx, c in enumerate(controls_all["tahoe"]["cells"]):
    tahoe_cells_meta.append({
        "cell_idx": idx,
        "cell_id": str(c.get("cell_id", f"tahoe_C{idx}")),
        "cell_line": extract_cell_line_label(c),
        "raw_meta_keys": sorted([k for k in c.keys() if k != "expression"]),
    })

print(f"[PASS] controls_sample.json SHA-256={controls_sha[:16]}... | tahoe={len(tahoe_cells_meta)}세포 x {len(tahoe_genes)}유전자 | k562={len(controls_all['k562']['cells'])}세포")
print("샘플 Tahoe 세포주 분포 상위 10:", pd.Series([m["cell_line"] for m in tahoe_cells_meta]).value_counts().head(10).to_dict())
'''),
        _code_cell('''# ============================================================
# [NB0-2] Tahoe-100M 메타데이터 & 사전계산 Pseudobulk DE 로드
# ============================================================
api = HfApi()
tahoe_files = sorted(api.list_repo_files(TAHOE_DATASET_ID, repo_type="dataset"))
print(f"Tahoe-100M 파일 수: {len(tahoe_files)}")

def find_first_matching(files, substrs):
    for f in files:
        fl = f.lower()
        if all(s in fl for s in substrs):
            return f
    return None

drug_meta_file = find_first_matching(tahoe_files, ["drug_metadata", ".parquet"])
cell_meta_file = find_first_matching(tahoe_files, ["cell_line_metadata", ".parquet"])
pb_files = [f for f in tahoe_files if "pseudobulk_differential_expression" in f.lower() and f.endswith(".parquet")]

assert drug_meta_file is not None, "Tahoe drug_metadata.parquet를 찾을 수 없습니다."
assert len(pb_files) > 0, "Tahoe pseudobulk_differential_expression parquet을 찾을 수 없습니다."
print(f"drug_metadata: {drug_meta_file} | cell_line_metadata: {cell_meta_file} | pseudobulk parquet 수: {len(pb_files)}")

df_drug_meta = pd.read_parquet(hf_hub_download(TAHOE_DATASET_ID, drug_meta_file, repo_type="dataset"))
df_cell_meta = (
    pd.read_parquet(hf_hub_download(TAHOE_DATASET_ID, cell_meta_file, repo_type="dataset"))
    if cell_meta_file
    else pd.DataFrame()
)
cell_line_alias_map = (
    build_cell_line_alias_map(df_cell_meta.to_dict(orient="records"))
    if not df_cell_meta.empty
    else {}
)
print("drug_metadata 컬럼:", list(df_drug_meta.columns))
print(f"cell_line_metadata 별칭 매핑 수: {len(cell_line_alias_map)}")

# 약물명 -> canonical_smiles 매핑 구축
drug_col_meta = next((c for c in ["drug", "drug_name", "compound"] if c in df_drug_meta.columns), df_drug_meta.columns[0])
smi_col_meta = next((c for c in ["canonical_smiles", "smiles", "SMILES"] if c in df_drug_meta.columns), None)
assert smi_col_meta is not None, f"SMILES 컬럼 누락: {list(df_drug_meta.columns)}"

tahoe_smiles_map = {}
for _, row in df_drug_meta.dropna(subset=[drug_col_meta, smi_col_meta]).iterrows():
    dname = str(row[drug_col_meta]).strip()
    smi = str(row[smi_col_meta]).strip()
    if dname and smi and smi.lower() != "nan":
        tahoe_smiles_map[dname.upper()] = (dname, smi)

print(f"유효 SMILES 보유 Tahoe 약물 수: {len(tahoe_smiles_map)}")

# Tahoe-100M pseudobulk은 총 1,026개 샤드(약 92 GB, 약 50개 세포주별 정렬)이므로
# 표준 대표 암세포주 A549 전체 14개 플레이트를 100% 포괄하는 앞쪽 22개 샤드(00000-00021, 약 1.8 GB)만
# 병렬 스트리밍 로드하고, 각 샤드 필터링 직후 디스크 캐시를 즉시 삭제해 2-3분 내 완료합니다.
import os as _os
from concurrent.futures import ThreadPoolExecutor
import pyarrow.parquet as pq

MAX_PB_SHARDS = 22
target_pb_files = pb_files[:MAX_PB_SHARDS]
valid_drug_uppers = set(tahoe_smiles_map.keys())
print(f"고속 선별 로드: 전체 {len(pb_files)}개 중 대표 세포주(A549 14개 플레이트 전수) 샤드 {len(target_pb_files)}개만 병렬 로드합니다.")

def _load_and_filter_shard(pbf: str):
    local_pb = hf_hub_download(TAHOE_DATASET_ID, pbf, repo_type="dataset")
    try:
        pq_cols = pq.ParquetFile(local_pb).schema.names
        cmap = resolve_column_map(pq_cols, required=("gene_name", "log2FoldChange", "drug"))
        conc_col = next((c for c in pq_cols if c.lower() in ("concentration", "dose", "drug_concentration", "conc")), None)
        keep_cols = [cmap["gene_name"], cmap["drug"], cmap["log2FoldChange"]]
        rename_map = {
            cmap["gene_name"]: "gene_name",
            cmap["drug"]: "drug",
            cmap["log2FoldChange"]: "log2FoldChange",
        }
        if "padj" in cmap:
            keep_cols.append(cmap["padj"])
            rename_map[cmap["padj"]] = "padj"
        if "cell_line" in cmap:
            keep_cols.append(cmap["cell_line"])
            rename_map[cmap["cell_line"]] = "cell_line"
        if conc_col is not None and conc_col not in keep_cols:
            keep_cols.append(conc_col)
            rename_map[conc_col] = "concentration"
        df_tmp = pd.read_parquet(local_pb, columns=keep_cols)
        sub = df_tmp.rename(columns=rename_map)
        sub = sub.dropna(subset=["log2FoldChange"])
        sub["drug_upper"] = sub["drug"].astype(str).str.strip().str.upper()
        sub = sub[sub["drug_upper"].isin(valid_drug_uppers)]
        sub["gene_upper"] = sub["gene_name"].astype(str).str.upper()
        sub = sub[sub["gene_upper"].isin(tahoe_gene_set)].copy()
        return sub
    finally:
        # 디스크 누적 방지: 필터링 완료 즉시 다운로드 원본 삭제
        try:
            real_p = _os.path.realpath(local_pb)
            if _os.path.exists(local_pb):
                _os.remove(local_pb)
            if real_p != local_pb and _os.path.exists(real_p):
                _os.remove(real_p)
        except Exception:
            pass

pb_frames = []
with ThreadPoolExecutor(max_workers=4) as ex:
    for idx_s, sub in enumerate(ex.map(_load_and_filter_shard, target_pb_files), start=1):
        pb_frames.append(sub)
        if idx_s % 5 == 0 or idx_s == len(target_pb_files):
            print(f"  [{idx_s:2d}/{len(target_pb_files)}] 샤드 처리 완료 (누적 유효 행: {sum(len(f) for f in pb_frames):,})", flush=True)

df_pb = pd.concat(pb_frames, ignore_index=True)
# 대표 완전 커버 세포주(A549 = ACH-000681)가 과반이면 균형 유지를 위해 A549 행만 사용
if "cell_line" in df_pb.columns:
    cl_counts = df_pb["cell_line"].astype(str).value_counts()
    print("로드된 세포주별 행 분포:", cl_counts.head(5).to_dict())
    if "ACH-000681" in cl_counts.index and cl_counts["ACH-000681"] >= 100000:
        df_pb = df_pb[df_pb["cell_line"].astype(str) == "ACH-000681"].copy()
        print("-> 완전 14-plate 커버 세포주 A549 (ACH-000681) 기준 균형 정렬 적용 완료")
if "concentration" in df_pb.columns:
    df_pb["conc_norm"] = df_pb["concentration"].map(normalize_concentration_str)
print(f"Tahoe 유전자 교집합 필터 후 pseudobulk 행 수: {len(df_pb):,} | 고유 약물 수: {df_pb['drug_upper'].nunique()}")
'''),
        _code_cell('''# ============================================================
# [NB0-3] 30종 화학적 다양성 약물 선정 + 7종 SMILES + BPE 토큰 거리 계산
# ============================================================
N_DRUGS_TARGET = 30
MIN_OVERLAP_GENES = 500

# 약물별 고유 유전자 수 및 기본 농도 추출
V1_DEFAULT_CONCS = {
    "SIMVASTATIN": "5.0 uM",
    "PANOBINOSTAT": "0.5 uM",
    "CELECOXIB": "5.0 uM",
    "NICLOSAMIDE": "5.0 uM",
    "TRAMETINIB": "0.5 uM",
}
gene_counts = df_pb.groupby("drug_upper")["gene_upper"].nunique()
conc_by_drug = {}
conc_matched_by_drug = {}
if "conc_norm" in df_pb.columns:
    for d_up, c_ser in df_pb.groupby("drug_upper")["conc_norm"]:
        sel_c, matched = select_drug_concentration(
            c_ser.dropna().tolist(),
            preferred_conc=V1_DEFAULT_CONCS.get(d_up),
            fallback=V1_DEFAULT_CONCS.get(d_up, "5.0 uM"),
        )
        conc_by_drug[d_up] = sel_c
        conc_matched_by_drug[d_up] = matched

eligible_drugs = sorted([d for d, cnt in gene_counts.items() if cnt >= MIN_OVERLAP_GENES and d in tahoe_smiles_map])
print(f"습식 정답(>={MIN_OVERLAP_GENES} 유전자) + SMILES 보유 후보 약물 수: {len(eligible_drugs)}")

# V1 핵심 약물 포함 상태 점검
v1_priority = [k for k in CORE_V1_DRUGS.keys() if k != "DMSO"]
v1_priority_up = {k.upper() for k in v1_priority}
missing_v1 = [k for k in v1_priority if k.upper() not in set(eligible_drugs)]
if missing_v1:
    print(f"[경고] Tahoe pseudobulk 후보에 없는 V1 핵심 약물: {missing_v1}")

# 후보별 RDKit 분자 서술자 추출
candidate_rows = []
for idx, d_up in enumerate(eligible_drugs):
    orig_name, orig_smi = tahoe_smiles_map[d_up]
    if d_up in ("DMSO", "DMSO_TF", "WATER"):
        continue
    try:
        variants, desc = build_seven_smiles_variants(orig_smi, seed_base=10000 + idx * 100)
    except Exception as exc:
        if d_up in v1_priority_up:
            print(f"[경고] V1 핵심 약물 '{orig_name}' SMILES 변형 생성 실패: {exc}")
        continue
    if d_up not in v1_priority_up and (desc["n_heavy_atoms"] < 5 or desc.get("n_distinct_rands", 0) < 3):
        continue
    candidate_rows.append({
        "drug": orig_name,
        "drug_upper": d_up,
        "tahoe_orig_smiles": orig_smi,
        "default_conc": conc_by_drug.get(d_up, V1_DEFAULT_CONCS.get(d_up, "5.0 uM")),
        "conc_matched_in_gt": bool(conc_matched_by_drug.get(d_up, False)),
        "n_gt_genes": int(gene_counts[d_up]),
        "smiles_len": len(orig_smi),
        **desc,
        "variants": variants,
    })

# V1 핵심 5종 우선 포함 + 나머지 다양성 최원점 선정
selected_drugs = select_diverse_drugs_greedy(
    candidate_rows,
    required_names=v1_priority,
    n_total=N_DRUGS_TARGET,
)
print(f"최종 선정 약물 수: {len(selected_drugs)} (V1 핵심 약물 포함 여부: {[d['drug'] for d in selected_drugs if d['drug_upper'] in v1_priority_up]})")

# Gemma 실제 BPE 토크나이저로 30 x 7 SMILES 토큰 거리 산출
for d_obj in selected_drugs:
    ref_smi = d_obj["tahoe_orig_smiles"]
    ref_toks = tokenizer.encode(ref_smi, add_special_tokens=False)
    rdkit_smi = next(v["smiles"] for v in d_obj["variants"] if v["variant"] == "RDKit_Arom")
    rdkit_toks = tokenizer.encode(rdkit_smi, add_special_tokens=False)
    for v_obj in d_obj["variants"]:
        v_toks = tokenizer.encode(v_obj["smiles"], add_special_tokens=False)
        v_obj["n_bpe_tokens"] = len(v_toks)
        v_obj["dist_vs_tahoe_orig"] = compute_token_distance_metrics(ref_smi, v_obj["smiles"], ref_toks, v_toks)
        v_obj["dist_vs_rdkit_arom"] = compute_token_distance_metrics(rdkit_smi, v_obj["smiles"], rdkit_toks, v_toks)

n_eq_arom = sum(1 for d in selected_drugs if d["tahoe_equals_rdkit_arom"])
n_eq_kek = sum(1 for d in selected_drugs if d["tahoe_equals_pubchem_kek"])
n_arom_drugs = sum(1 for d in selected_drugs if d["has_aromatic_bonds"])
n_chiral_drugs = sum(1 for d in selected_drugs if d["has_stereocenters"])
print(f"[형식 정찰] Tahoe_Orig == RDKit_Arom: {n_eq_arom}/{len(selected_drugs)} | Tahoe_Orig == PubChem_Kek: {n_eq_kek}/{len(selected_drugs)}")
print(f"[다양성] 방향족 약물: {n_arom_drugs}/{len(selected_drugs)} | 입체중심 보유 약물: {n_chiral_drugs}/{len(selected_drugs)}")

# 선정된 30종 + V1 재창출 핵심 약물 습식 정답 JSON 캐시 생성 (농도 매칭 필터 적용)
selected_conc_map = {d["drug_upper"]: d["default_conc"] for d in selected_drugs}
for d_up, d_c in V1_DEFAULT_CONCS.items():
    selected_conc_map.setdefault(d_up, d_c)
selected_uppers = set(selected_conc_map.keys()) | {k.upper() for k in CORE_V1_DRUGS.keys()}
df_pb_sel = df_pb[df_pb["drug_upper"].isin(selected_uppers)].copy()

tahoe_gt_cache = {"pan_cell_line": {}, "by_cell_line": {}, "conc_filter_meta": {}}
for d_up, grp in df_pb_sel.groupby("drug_upper"):
    target_conc = selected_conc_map.get(d_up)
    grp_use = grp
    conc_filtered = False
    if target_conc and "conc_norm" in grp.columns:
        sub_c = grp[grp["conc_norm"] == target_conc]
        if len(sub_c) >= 100:
            grp_use = sub_c
            conc_filtered = True
    tahoe_gt_cache["conc_filter_meta"][d_up] = {
        "target_conc": target_conc,
        "conc_filtered": conc_filtered,
        "n_rows_used": int(len(grp_use)),
        "n_rows_total": int(len(grp)),
    }
    # 판-세포주(pan-cell-line) 유전자별 중앙값 LFC & 최소 padj 집계
    pan_lfc = grp_use.groupby("gene_upper")["log2FoldChange"].median().to_dict()
    pan_padj = grp_use.groupby("gene_upper")["padj"].min().to_dict() if "padj" in grp_use.columns else {}
    tahoe_gt_cache["pan_cell_line"][d_up] = {
        "lfc": {g: round(float(v), 5) for g, v in pan_lfc.items() if np.isfinite(v)},
        "padj": {g: float(v) for g, v in pan_padj.items() if np.isfinite(v)},
    }
    if "cell_line" in grp_use.columns:
        cl_dict = {}
        for cl_val, cl_grp in grp_use.groupby("cell_line"):
            cl_key = str(cl_val).strip()
            cl_lfc = cl_grp.groupby("gene_upper")["log2FoldChange"].median().to_dict()
            cl_padj = cl_grp.groupby("gene_upper")["padj"].min().to_dict() if "padj" in cl_grp.columns else {}
            cl_dict[cl_key] = {
                "lfc": {g: round(float(v), 5) for g, v in cl_lfc.items() if np.isfinite(v)},
                "padj": {g: float(v) for g, v in cl_padj.items() if np.isfinite(v)},
            }
        tahoe_gt_cache["by_cell_line"][d_up] = cl_dict

gt_sha = atomic_write_json(ARTIFACTS_DIR / "tahoe_pseudobulk_gt.json", tahoe_gt_cache, indent=0)
print(f"[OK] tahoe_pseudobulk_gt.json 저장 완료 (약물 {len(tahoe_gt_cache['pan_cell_line'])}종, SHA-256={gt_sha[:12]}...)")
'''),
        _code_cell('''# ============================================================
# [NB0-4] Replogle K562 CRISPR 표적 선정 & 매니페스트 최종 봉인
# ============================================================
kg_upper = {str(k).upper(): str(v).strip() for k, v in kg_sentences.items()}

# Replogle K562 습식 정답 선택적 정찰 및 로드
k562_gt_cache = {"source": REPLOGLE_HF_DATASET_ID, "available": False, "targets": {}}
try:
    rep_files = sorted(api.list_repo_files(REPLOGLE_HF_DATASET_ID, repo_type="dataset"))
    cand_pq = [f for f in rep_files if f.endswith(".parquet") and ("k562" in f.lower() or "pseudobulk" in f.lower() or "lfc" in f.lower())]
    print("Replogle HF parquet 후보:", cand_pq[:10])
    if cand_pq:
        df_rep = pd.read_parquet(hf_hub_download(REPLOGLE_HF_DATASET_ID, cand_pq[0], repo_type="dataset"))
        cmap_r = resolve_column_map(df_rep.columns, required=("gene_name", "log2FoldChange"))
        pert_col = next((c for c in ["target_gene", "perturbation", "gene_target", "drug", "guide_target"] if c in df_rep.columns), None)
        if pert_col is not None:
            df_rep["gene_u"] = df_rep[cmap_r["gene_name"]].astype(str).str.upper()
            df_rep["pert_u"] = df_rep[pert_col].astype(str).str.upper()
            df_rep = df_rep[df_rep["gene_u"].isin(k562_gene_set)]
            for t_up, grp in df_rep.groupby("pert_u"):
                if t_up in kg_upper and len(grp) >= 200:
                    lfc_map = grp.groupby("gene_u")[cmap_r["log2FoldChange"]].median().to_dict()
                    k562_gt_cache["targets"][t_up] = {
                        "lfc": {g: round(float(v), 5) for g, v in lfc_map.items() if np.isfinite(v)}
                    }
            k562_gt_cache["available"] = len(k562_gt_cache["targets"]) > 0
            k562_gt_cache["source_file"] = cand_pq[0]
except Exception as exc:
    print(f"[주의] Replogle HF 자동 파싱 생략 (NB3 내부 일관성/KG 절제 감사는 정상 진행): {exc}")

# K562 12개 표적 선정: V1 연속성(MYC, HSPA5) -> Replogle 습식 정답 보유 표적 우선 -> 우선순위/KG 교집합 보충
selected_k562 = []
for anchor in ("MYC", "HSPA5"):
    if anchor in kg_upper and anchor in k562_gene_set and anchor not in selected_k562:
        selected_k562.append(anchor)

if k562_gt_cache["available"]:
    gt_target_set = set(k562_gt_cache["targets"].keys())
    for g in K562_PRIORITY_TARGETS:
        gu = g.upper()
        if len(selected_k562) >= 12:
            break
        if gu in gt_target_set and gu in kg_upper and gu in k562_gene_set and gu not in selected_k562:
            selected_k562.append(gu)
    for gu in sorted(gt_target_set):
        if len(selected_k562) >= 12:
            break
        if gu in kg_upper and gu in k562_gene_set and gu not in selected_k562:
            selected_k562.append(gu)

for g in K562_PRIORITY_TARGETS:
    gu = g.upper()
    if len(selected_k562) >= 12:
        break
    if gu in kg_upper and gu in k562_gene_set and gu not in selected_k562:
        selected_k562.append(gu)
for gu in sorted(kg_upper.keys()):
    if len(selected_k562) >= 12:
        break
    if gu in k562_gene_set and gu not in selected_k562:
        selected_k562.append(gu)
selected_k562 = selected_k562[:12]

k562_gt_sha = atomic_write_json(ARTIFACTS_DIR / "k562_replogle_gt.json", k562_gt_cache, indent=0)

manifest = {
    "version": "auditcell_v2.0",
    "model_id": MODEL_ID,
    "pinned_commit_sha": PINNED_COMMIT_SHA,
    "controls_sample_sha256": controls_sha,
    "kg_sentences_sha256": kg_sha,
    "tahoe_md_sha256": tahoe_md_sha,
    "k562_md_sha256": k562_md_sha,
    "tahoe_gt_sha256": gt_sha,
    "k562_gt_sha256": k562_gt_sha,
    "k562_gt_available": k562_gt_cache["available"],
    "cell_line_alias_map": cell_line_alias_map,
    "tahoe_cells_meta": tahoe_cells_meta,
    "drugs": selected_drugs,
    "k562_targets": [
        {"gene": g, "kg_sentence": kg_upper[g], "has_replogle_gt": g in k562_gt_cache["targets"]}
        for g in selected_k562
    ],
}

manifest_path = ARTIFACTS_DIR / "v2_experiment_manifest.json"
man_sha = atomic_write_json(manifest_path, manifest, indent=2)
ok, errs = verify_v2_manifest(manifest_path)
assert ok, f"매니페스트 Fail-Closed 검증 실패: {errs}"
print(f"\\n[PASS] NB0 완료! 매니페스트 봉인 SHA-256={man_sha[:16]}... | 약물 {len(selected_drugs)}종 | K562 표적 {len(selected_k562)}종")
'''),
    ]
    return _wrap_notebook(cells, pkg_hashes, gpu=False)


def build_nb1(
    pkg_sources: Dict[str, str],
    pkg_hashes: Dict[str, str],
    shard_idx: int = 0,
    num_shards: int = 1,
    gpu_type: str = "A100",
) -> Dict[str, Any]:
    """NB1: Fail-Closed Batch-vs-Single 패리티 게이트 + 30종 약물 x 7종 SMILES 감사 (L4/A100, 샤딩+중복제거 지원)."""
    shard_badge = f" (Shard {shard_idx + 1}/{num_shards}, L4 병렬용)" if num_shards > 1 and shard_idx >= 0 else ""
    cells = [
        _md_cell(f"""# AuditCell V2 - NB1{shard_badge}: Fail-Closed 패리티 게이트 & 30종 약물 SMILES 전면 감사

- **권장 런타임**: NVIDIA {gpu_type} (L4 24GB 또는 A100 40GB-80GB), 공식 `bfloat16`, `max_new_tokens=2048`
- **샤딩 및 중복 제거**: 동일 프롬프트(Greedy 80건) 자동 캐시 + Drive FUSE 충돌 없는 독립 샤드 파일(`shards/`) + 완료 시 자동 병합
- **예상 소요**:
  - 단일 실행: A100 약 20-30분 / L4 약 12-13시간 (중복 제거 적용)
  - **L4 4분할 병렬(`NUM_SHARDS=4`)**: 탭당 **약 3-3.5시간** (약 8-10 CU/탭, 완료 탭 자동 GPU 해제)
- **수행 작업**:
  1. **Fail-Closed Batch-vs-Single 패리티 게이트** (`parity_gate.json` 존재 시 즉시 재사용)
  2. **V2-Exp 2**: 30종 약물 x 7종 SMILES x 2세포(`C0`, `C4`) = 420회 + DMSO 2회 (고유 프롬프트 342건만 추론 후 클론)
  3. **BPE 토큰 거리 -> 전사체 붕괴 & 습식 정확도 하락** 실시간 원인 분석 + 원자적 JSONL 체크포인트"""),
        _code_cell(_build_bootstrap_cell(pkg_sources, pkg_hashes)),
        _code_cell('''!pip install -q -U transformers accelerate safetensors huggingface_hub
'''),
        _code_cell(f'''# ============================================================
# [NB1-1] 매니페스트·습식 정답·CellGemma bf16 모델 및 Tahoe 디코더 로드
# ============================================================
import gc
import json
import time
import numpy as np
import pandas as pd
import torch
import safetensors.torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from auditcell_v2.checkpoint import (
    AtomicJSONLCheckpointer,
    atomic_write_json,
    get_shard_jsonl_path,
    load_completed_with_shards,
    merge_shards_into_main,
)
from auditcell_v2.config import (
    CORE_V1_DRUGS,
    DEFAULT_MAX_NEW_TOKENS,
    MODEL_ID,
    PATHWAY_MODULES,
    PINNED_COMMIT_SHA,
    ParityThresholds,
)
from auditcell_v2.decoder import build_torch_expression_decoder, reconstruct_expression
from auditcell_v2.ground_truth import align_prediction_and_truth, evaluate_prediction_vs_truth
from auditcell_v2.inference import (
    ParityGateResult,
    evaluate_parity_records,
    group_jobs_by_prompt,
    load_cellgemma_model_and_tokenizer,
    plan_length_buckets,
    run_batched_generation,
    select_certified_batch_size,
    select_shard_items,
)
from auditcell_v2.metrics import (
    compute_pathway_scores,
    jaccard_signed,
    residual_pearson_r,
    sign_flip_rate,
)
from auditcell_v2.prompts import (
    build_cellgemma_prompt,
    build_drug_perturbation_text,
    load_control_cell,
)
from auditcell_v2.smiles_audit import (
    analyze_bpe_distance_root_cause,
    analyze_bpe_drug_level,
    deduplicate_exp2_rows,
    summarize_exp2_aromatic_stratification,
)

SHARD_IDX = {shard_idx}       # 0..(NUM_SHARDS-1), -1이면 추론 없이 병합·요약만 수행(CPU 가능)
NUM_SHARDS = {num_shards}      # 병렬 분할 수 (단일 실행=1, 4탭 병렬=4)
RUN_STOCHASTIC_EXP2 = True  # 상위 10종 약물 x 3변형 x 3시드(temp=0.7) = 90회 민감도 대조

manifest = json.loads((ARTIFACTS_DIR / "v2_experiment_manifest.json").read_text(encoding="utf-8"))
tahoe_gt = json.loads((ARTIFACTS_DIR / "tahoe_pseudobulk_gt.json").read_text(encoding="utf-8"))

def hf_json(name: str):
    with open(hf_hub_download(MODEL_ID, name, revision=PINNED_COMMIT_SHA), encoding="utf-8") as f:
        return json.load(f)

controls_all = hf_json("controls_sample.json")
tahoe_md = hf_json("decoders/tahoe/mean_delta_global.json")
dec_cfg = hf_json("decoders/tahoe/config.json")
tahoe_decoder = build_torch_expression_decoder(dec_cfg["input_dim"], dec_cfg["hidden_dims"])
tahoe_decoder.load_state_dict(
    safetensors.torch.load_file(hf_hub_download(MODEL_ID, "decoders/tahoe/model.safetensors", revision=PINNED_COMMIT_SHA))
)
tahoe_decoder.eval()
cells_cache = {{cidx: load_control_cell(controls_all, "tahoe", cidx, tahoe_md) for cidx in (0, 4)}}

if SHARD_IDX == -1:
    model = None
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=PINNED_COMMIT_SHA)
    gpu_name = "CPU-MergeOnly"
    vram_gb = 0.0
    print(f"[OK] 병합·요약 전용 모드(SHARD_IDX=-1, NUM_SHARDS={{NUM_SHARDS}}) 준비 완료.")
else:
    assert torch.cuda.is_available(), "GPU가 연결되지 않았습니다! L4 또는 A100 GPU를 선택해 주세요."
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    gpu_name = torch.cuda.get_device_name(0)
    assert vram_gb >= 20.0, f"NB1은 공식 bfloat16 실행을 위해 20GB 이상 GPU가 필요합니다(현재 {{vram_gb:.1f}}GB)."
    print(f"▶ 모델 로드 중: {{MODEL_ID}} ({{PINNED_COMMIT_SHA[:8]}}) | GPU={{gpu_name}} ({{vram_gb:.1f}} GB) | Shard={{SHARD_IDX}}/{{NUM_SHARDS}}")
    model, tokenizer = load_cellgemma_model_and_tokenizer(use_4bit=False)
    print("[OK] 모델 및 Tahoe 디코더(bf16) 로드 완료.")
'''),
        _code_cell('''# ============================================================
# [NB1-2] 필수 Fail-Closed Batch-vs-Single 패리티 게이트 (bs=1 vs 4 vs 8)
# ============================================================
parity_path = ARTIFACTS_DIR / "parity_gate.json"
if parity_path.is_file():
    parity_doc = json.loads(parity_path.read_text(encoding="utf-8"))
    CERTIFIED_BS = int(parity_doc["certified_batch_size"])
    print(f"[RESUME] 기존 인증 패리티 게이트 로드 완료: certified_batch_size={CERTIFIED_BS}")
else:
    assert model is not None, "parity_gate.json이 없어 최소 1회 GPU 실행이 필요합니다."
    probe_specs = []
    for idx, d_obj in enumerate(manifest["drugs"][:8]):
        cidx = 0 if idx % 2 == 0 else 4
        cell = cells_cache[cidx]
        pert = build_drug_perturbation_text("Unknown_Compound", d_obj["tahoe_orig_smiles"], d_obj.get("default_conc", "5.0 uM"))
        prompt = build_cellgemma_prompt(pert, cell.genes, cell.ctrl_expr, cell.baseline)
        probe_specs.append({
            "key": f"probe_{idx}_{d_obj['drug']}_C{cidx}",
            "cell_idx": cidx,
            "prompt": prompt,
            "tok_len": len(tokenizer.encode(prompt, add_special_tokens=False)),
        })

    def _run_probes(bs: int):
        buckets = plan_length_buckets(probe_specs, [p["tok_len"] for p in probe_specs], batch_size=bs)
        out_map = {}
        t0 = time.time()
        for bucket in buckets:
            prompts = [item["prompt"] for _, item in bucket]
            gens = run_batched_generation(
                model, tokenizer, prompts, do_sample=False, max_new_tokens=DEFAULT_MAX_NEW_TOKENS, seed=42
            )
            for (_, item), (gids, txt) in zip(bucket, gens):
                cell = cells_cache[item["cell_idx"]]
                rec = reconstruct_expression(
                    txt, cell.genes, cell.ctrl_expr, cell.baseline, tahoe_decoder, input_dim=dec_cfg["input_dim"]
                )
                out_map[item["key"]] = {
                    "text": txt,
                    "n_gen_tokens": len(gids),
                    "res_lfc": rec.res_lfc,
                    "pred_lfc": rec.pred_lfc,
                    "up": rec.up,
                    "down": rec.down,
                }
        return out_map, round(time.time() - t0, 2)

    print("▶ 패리티 기준선 실행 중 (batch_size=1, 8 probes)...")
    single_map, t_bs1 = _run_probes(1)
    gate_results = []
    timings = {"bs1_sec": t_bs1}
    candidate_bs_list = [2, 4, 8] if vram_gb >= 35.0 else [2, 4]
    for bs in candidate_bs_list:
        print(f"▶ 패리티 대조 실행 중 (batch_size={bs})...")
        try:
            b_map, t_b = _run_probes(bs)
            timings[f"bs{bs}_sec"] = t_b
            res = evaluate_parity_records(single_map, b_map, batch_size=bs, thresholds=ParityThresholds())
            gate_results.append(res)
            print(f"   bs={bs}: passed={res.passed} | exact={res.exact_text_match_rate:.3f} | mean_r_res={res.mean_r_res:.5f} | min_r_res={res.min_r_res:.5f} | max_flip={res.max_sign_flip_pct:.3f}% | time={t_b}s (speedup {t_bs1 / max(t_b, 0.1):.2f}x)")
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower():
                raise
            gc.collect()
            torch.cuda.empty_cache()
            timings[f"bs{bs}_sec"] = None
            oom_res = ParityGateResult(
                batch_size=int(bs),
                n_probes=len(single_map),
                passed=False,
                exact_text_match_rate=0.0,
                mean_r_res=0.0,
                min_r_res=0.0,
                mean_r_full=0.0,
                min_r_full=0.0,
                mean_jac100=0.0,
                max_sign_flip_pct=100.0,
                max_abs_lfc_diff=999.0,
                failed_reasons=[f"CUDA OOM at batch_size={bs}"],
            )
            gate_results.append(oom_res)
            print(f"   [OOM 안전 폴백] bs={bs} VRAM 초과 -> 캐시 해제 후 하위 인증 배치로 자동 유지.")
            break

    CERTIFIED_BS = select_certified_batch_size(gate_results)
    parity_doc = {
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "precision": "bfloat16",
        "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
        "certified_batch_size": CERTIFIED_BS,
        "timings": timings,
        "gates": [g.to_dict() for g in gate_results],
    }
    atomic_write_json(parity_path, parity_doc, indent=2)
    print(f"[PASS] 패리티 게이트 봉인 완료 -> certified_batch_size={CERTIFIED_BS}")
'''),
        _code_cell('''# ============================================================
# [NB1-3] V2-Exp 2: 30종 약물 x 7종 SMILES x 2세포 (중복 프롬프트 제거 + 샤드 병렬 실행)
# ============================================================
exp2_main_path = ARTIFACTS_DIR / "exp2_smiles_audit.jsonl"
completed, corrupt_cnt = load_completed_with_shards(exp2_main_path)
if corrupt_cnt > 0:
    print(f"[복구] 손상된 JSONL 라인 {corrupt_cnt}건 자동 격리 완료.")

exp2_write_path = (
    exp2_main_path
    if (NUM_SHARDS == 1 or SHARD_IDX == -1)
    else get_shard_jsonl_path(exp2_main_path, SHARD_IDX, NUM_SHARDS)
)
cp_exp2 = AtomicJSONLCheckpointer(exp2_write_path)

all_jobs = []
for cidx in (0, 4):
    cell = cells_cache[cidx]
    rk = f"EXP2|DMSO|Vehicle|C{cidx}|greedy"
    pert = build_drug_perturbation_text("DMSO", CORE_V1_DRUGS["DMSO"], "0.05 uM")
    prompt = build_cellgemma_prompt(pert, cell.genes, cell.ctrl_expr, cell.baseline)
    all_jobs.append({
        "run_key": rk, "drug": "DMSO", "drug_upper": "DMSO",
        "variant": "Vehicle", "variant_group": "vehicle",
        "smiles": CORE_V1_DRUGS["DMSO"], "cell_idx": cidx,
        "prompt": prompt, "tok_len": len(tokenizer.encode(prompt, add_special_tokens=False)),
    })

for d_obj in manifest["drugs"]:
    d_conc = d_obj.get("default_conc", "5.0 uM")
    for v_obj in d_obj["variants"]:
        for cidx in (0, 4):
            rk = f"EXP2|{d_obj['drug']}|{v_obj['variant']}|C{cidx}|greedy"
            cell = cells_cache[cidx]
            pert = build_drug_perturbation_text("Unknown_Compound", v_obj["smiles"], d_conc)
            prompt = build_cellgemma_prompt(pert, cell.genes, cell.ctrl_expr, cell.baseline)
            all_jobs.append({
                "run_key": rk,
                "drug": d_obj["drug"],
                "drug_upper": d_obj["drug_upper"],
                "conc": d_conc,
                "variant": v_obj["variant"],
                "variant_group": v_obj["variant_group"],
                "smiles": v_obj["smiles"],
                "cell_idx": cidx,
                "dist_vs_tahoe_orig": v_obj["dist_vs_tahoe_orig"],
                "dist_vs_rdkit_arom": v_obj["dist_vs_rdkit_arom"],
                "prompt": prompt,
                "tok_len": len(tokenizer.encode(prompt, add_special_tokens=False)),
            })

expected_exp2_keys = {j["run_key"] for j in all_jobs}

def _build_exp2_record(item, n_gen_tokens: int, txt: str, dedup_source_rk=None):
    cell = cells_cache[item["cell_idx"]]
    rec = reconstruct_expression(
        txt, cell.genes, cell.ctrl_expr, cell.baseline, tahoe_decoder, input_dim=dec_cfg["input_dim"]
    )
    p_scores = compute_pathway_scores(rec.pred_lfc, cell.genes, PATHWAY_MODULES)
    gt_entry = tahoe_gt["pan_cell_line"].get(item["drug_upper"])
    gt_metrics = {}
    if gt_entry and gt_entry.get("lfc"):
        _, p_al, t_al, q_al = align_prediction_and_truth(
            cell.genes, rec.pred_lfc, gt_entry["lfc"], gt_entry.get("padj")
        )
        if len(p_al) > 0:
            gt_metrics = evaluate_prediction_vs_truth(p_al, t_al, q_al, top_ks=(50, 100))
    out_rec = {
        "run_key": item["run_key"],
        "drug": item["drug"],
        "drug_upper": item["drug_upper"],
        "variant": item["variant"],
        "variant_group": item["variant_group"],
        "smiles": item["smiles"],
        "cell_idx": item["cell_idx"],
        "decode_mode": "greedy",
        "precision": "bfloat16",
        "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
        "n_gen_tokens": int(n_gen_tokens),
        "n_up": len(rec.up),
        "n_dn": len(rec.down),
        "sign_violation_count": rec.sign_violation_count,
        "max_sign_violation": round(rec.max_sign_violation, 6),
        "pathway_scores": p_scores,
        "gt_metrics_raw": gt_metrics,
        "dist_vs_tahoe_orig": item.get("dist_vs_tahoe_orig", {}),
        "dist_vs_rdkit_arom": item.get("dist_vs_rdkit_arom", {}),
        "text": txt,
    }
    if dedup_source_rk is not None:
        out_rec["dedup_source_run_key"] = dedup_source_rk
    return out_rec

prompt_groups = group_jobs_by_prompt(all_jobs)
clone_records = []
pending_groups = []
for grp in prompt_groups:
    present_rks = [it["run_key"] for it in grp if it["run_key"] in completed]
    if present_rks:
        src_rk = present_rks[0]
        src_rec = completed[src_rk]
        if SHARD_IDX in (0, -1) or NUM_SHARDS == 1:
            for it in grp:
                if it["run_key"] not in completed:
                    cloned = _build_exp2_record(it, src_rec["n_gen_tokens"], src_rec["text"], dedup_source_rk=src_rk)
                    clone_records.append(cloned)
                    completed[cloned["run_key"]] = cloned
    else:
        pending_groups.append(grp)

if clone_records:
    cp_exp2.append_many(clone_records)
    print(f"[중복 캐시] 기존 완료 프롬프트 재사용으로 {len(clone_records)}건 즉시 클론 완료 (GPU 0회).")

my_groups = select_shard_items(pending_groups, SHARD_IDX, NUM_SHARDS)
print(
    f"▶ Exp 2 진행 현황: 전체 {len(all_jobs)}건(고유 프롬프트 {len(prompt_groups)}건) | "
    f"기존 완료 {len(completed)}건 | 미완료 고유 그룹 {len(pending_groups)}건 | "
    f"내 샤드({SHARD_IDX}/{NUM_SHARDS}) 담당 {len(my_groups)}그룹 (총 {sum(len(g) for g in my_groups)}건) | certified_bs={CERTIFIED_BS}"
)

if my_groups and model is not None:
    buckets = plan_length_buckets(my_groups, [g[0]["tok_len"] for g in my_groups], batch_size=CERTIFIED_BS)
    t_start = time.time()
    done_groups = 0
    for b_idx, bucket in enumerate(buckets, start=1):
        t0 = time.time()
        prompts = [grp[0]["prompt"] for _, grp in bucket]
        gens = run_batched_generation(
            model, tokenizer, prompts, do_sample=False, max_new_tokens=DEFAULT_MAX_NEW_TOKENS, seed=42
        )
        batch_records = []
        for (_, grp), (gids, txt) in zip(bucket, gens):
            primary_rk = grp[0]["run_key"]
            for g_i, item in enumerate(grp):
                out_rec = _build_exp2_record(
                    item,
                    len(gids),
                    txt,
                    dedup_source_rk=(None if g_i == 0 else primary_rk),
                )
                batch_records.append(out_rec)
                completed[out_rec["run_key"]] = out_rec
        cp_exp2.append_many(batch_records)
        done_groups += len(bucket)
        el = time.time() - t0
        eta_min = ((time.time() - t_start) / max(done_groups, 1)) * (len(my_groups) - done_groups) / 60.0
        print(f"   [Shard {SHARD_IDX} Batch {b_idx:3d}/{len(buckets)}] +{len(batch_records)}건 ({el:4.1f}s) | 그룹 {done_groups}/{len(my_groups)} | 남은시간 약 {eta_min:.1f}분")

if exp2_write_path.is_file():
    cp_exp2.compact()
print(f"[PASS] Exp 2 내 샤드 작업 완료 (샤드 파일: {exp2_write_path.name})")
'''),
        _code_cell('''# ============================================================
# [NB1-4] 확률적 민감도 대조(샤딩) + 전체 완료 시 자동 병합·요약
# ============================================================
stoch_main_path = ARTIFACTS_DIR / "exp2_smiles_stochastic.jsonl"
expected_stoch_keys = set()
if RUN_STOCHASTIC_EXP2:
    comp_stoch, _ = load_completed_with_shards(stoch_main_path)
    stoch_write_path = (
        stoch_main_path
        if (NUM_SHARDS == 1 or SHARD_IDX == -1)
        else get_shard_jsonl_path(stoch_main_path, SHARD_IDX, NUM_SHARDS)
    )
    cp_stoch = AtomicJSONLCheckpointer(stoch_write_path)

    all_stoch_jobs = []
    for d_obj in manifest["drugs"][:10]:
        d_conc = d_obj.get("default_conc", "5.0 uM")
        v_map = {v["variant"]: v["smiles"] for v in d_obj["variants"]}
        for vname in ("Tahoe_Orig", "PubChem_Kek", "Rand1"):
            for sd in (1, 2, 3):
                rk = f"EXP2_STOCH|{d_obj['drug']}|{vname}|C4|seed{sd}"
                expected_stoch_keys.add(rk)
                if rk in comp_stoch:
                    continue
                cell4 = cells_cache[4]
                pert = build_drug_perturbation_text("Unknown_Compound", v_map[vname], d_conc)
                prompt = build_cellgemma_prompt(pert, cell4.genes, cell4.ctrl_expr, cell4.baseline)
                all_stoch_jobs.append({
                    "run_key": rk, "drug": d_obj["drug"], "variant": vname,
                    "seed": sd, "prompt": prompt,
                })

    my_stoch = select_shard_items(all_stoch_jobs, SHARD_IDX, NUM_SHARDS)
    print(f"▶ Exp 2 확률적 민감도 대조(temp=0.7): 기존 {len(comp_stoch)}건 | 전체 남은 {len(all_stoch_jobs)}건 | 내 샤드({SHARD_IDX}/{NUM_SHARDS}) {len(my_stoch)}건")
    if my_stoch and model is not None:
        t_st = time.time()
        for idx_s, item in enumerate(my_stoch, start=1):
            (gids, txt), = run_batched_generation(
                model, tokenizer, [item["prompt"]], do_sample=True, temperature=0.7,
                max_new_tokens=DEFAULT_MAX_NEW_TOKENS, seed=item["seed"]
            )
            out_s = {
                "run_key": item["run_key"], "drug": item["drug"], "variant": item["variant"],
                "cell_idx": 4, "seed": item["seed"], "n_gen_tokens": len(gids), "text": txt,
            }
            cp_stoch.append_record(out_s)
            comp_stoch[out_s["run_key"]] = out_s
            if idx_s % 5 == 0 or idx_s == len(my_stoch):
                eta_s = ((time.time() - t_st) / idx_s) * (len(my_stoch) - idx_s) / 60.0
                print(f"   [Shard {SHARD_IDX} Stoch {idx_s:2d}/{len(my_stoch)}] {item['drug']} {item['variant']} seed={item['seed']} | 남은시간 약 {eta_s:.1f}분")
    if stoch_write_path.is_file():
        cp_stoch.compact()

if NUM_SHARDS > 1:
    time.sleep(5)

completed, _ = load_completed_with_shards(exp2_main_path)
comp_stoch, _ = load_completed_with_shards(stoch_main_path) if RUN_STOCHASTIC_EXP2 else ({}, 0)

exp2_ready = expected_exp2_keys.issubset(completed.keys())
stoch_ready = (not RUN_STOCHASTIC_EXP2) or expected_stoch_keys.issubset(comp_stoch.keys())
print(f"\\n▶ 전체 샤드 합산 현황: Exp2={len(completed)}/{len(expected_exp2_keys)} | Stoch={len(comp_stoch)}/{len(expected_stoch_keys)}")

if exp2_ready:
    n_merged_exp2 = merge_shards_into_main(exp2_main_path)
    print(f"[MERGE] exp2_smiles_audit.jsonl 통합 봉인 완료 ({n_merged_exp2}건)")

    if RUN_STOCHASTIC_EXP2 and stoch_ready:
        n_merged_stoch = merge_shards_into_main(stoch_main_path)
        print(f"[MERGE] exp2_smiles_stochastic.jsonl 통합 봉인 완료 ({n_merged_stoch}건)")
        cell4 = cells_cache[4]
        stoch_rec_cache = {
            rk: reconstruct_expression(
                r["text"], cell4.genes, cell4.ctrl_expr, cell4.baseline, tahoe_decoder, input_dim=dec_cfg["input_dim"]
            )
            for rk, r in comp_stoch.items()
        }
        within_r, cross_kek_r, cross_rand1_r = [], [], []
        for d_obj in manifest["drugs"][:10]:
            dn = d_obj["drug"]
            orig_recs = [stoch_rec_cache[f"EXP2_STOCH|{dn}|Tahoe_Orig|C4|seed{sd}"] for sd in (1, 2, 3) if f"EXP2_STOCH|{dn}|Tahoe_Orig|C4|seed{sd}" in stoch_rec_cache]
            kek_recs = [stoch_rec_cache[f"EXP2_STOCH|{dn}|PubChem_Kek|C4|seed{sd}"] for sd in (1, 2, 3) if f"EXP2_STOCH|{dn}|PubChem_Kek|C4|seed{sd}" in stoch_rec_cache]
            r1_recs = [stoch_rec_cache[f"EXP2_STOCH|{dn}|Rand1|C4|seed{sd}"] for sd in (1, 2, 3) if f"EXP2_STOCH|{dn}|Rand1|C4|seed{sd}" in stoch_rec_cache]
            for i in range(len(orig_recs)):
                for j in range(i + 1, len(orig_recs)):
                    within_r.append(residual_pearson_r(orig_recs[i].res_lfc, orig_recs[j].res_lfc))
            for a, b in zip(orig_recs, kek_recs):
                cross_kek_r.append(residual_pearson_r(a.res_lfc, b.res_lfc))
            for a, b in zip(orig_recs, r1_recs):
                cross_rand1_r.append(residual_pearson_r(a.res_lfc, b.res_lfc))
        stoch_summary = {
            "n_runs": len(comp_stoch),
            "within_tahoe_orig_3seed_mean_r_res": round(float(np.mean(within_r)), 4) if within_r else None,
            "cross_tahoe_vs_kek_mean_r_res": round(float(np.mean(cross_kek_r)), 4) if cross_kek_r else None,
            "cross_tahoe_vs_rand1_mean_r_res": round(float(np.mean(cross_rand1_r)), 4) if cross_rand1_r else None,
        }
        atomic_write_json(ARTIFACTS_DIR / "exp2_stochastic_summary.json", stoch_summary, indent=2)
        print("[Exp2 확률적 민감도 대조 요약 (temp=0.7)]:", stoch_summary)

    reconstructed_cache = {}
    for rk, rec in completed.items():
        cell = cells_cache[int(rec["cell_idx"])]
        reconstructed_cache[rk] = reconstruct_expression(
            rec["text"], cell.genes, cell.ctrl_expr, cell.baseline, tahoe_decoder, input_dim=dec_cfg["input_dim"]
        )

    def _to_finite_float(val):
        if val is None:
            return np.nan
        f = float(val)
        return f if np.isfinite(f) else np.nan

    pair_rows = []
    for d_obj in manifest["drugs"]:
        dname = d_obj["drug"]
        d_up = d_obj["drug_upper"]
        gt_entry = tahoe_gt["pan_cell_line"].get(d_up)
        for cidx in (0, 4):
            cell = cells_cache[cidx]
            dmso_rec = reconstructed_cache[f"EXP2|DMSO|Vehicle|C{cidx}|greedy"]
            ref_key = f"EXP2|{dname}|Tahoe_Orig|C{cidx}|greedy"
            ref_rec = reconstructed_cache[ref_key]
            ref_gt_r = _to_finite_float(completed[ref_key].get("gt_metrics_raw", {}).get("top50_pearson_r"))
            for v_obj in d_obj["variants"]:
                vname = v_obj["variant"]
                vk = f"EXP2|{dname}|{vname}|C{cidx}|greedy"
                cur = reconstructed_cache[vk]
                r_res = residual_pearson_r(ref_rec.res_lfc, cur.res_lfc)
                r_full = residual_pearson_r(ref_rec.pred_lfc, cur.pred_lfc)
                jac = jaccard_signed(ref_rec.up, ref_rec.down, cur.up, cur.down, k=100)
                flips = sign_flip_rate(ref_rec.up, ref_rec.down, cur.up, cur.down)
                cur_gt_r = _to_finite_float(completed[vk].get("gt_metrics_raw", {}).get("top50_pearson_r"))
                cur_gt_vcal_r = np.nan
                if gt_entry and gt_entry.get("lfc"):
                    vcal_vec = cur.pred_lfc - dmso_rec.pred_lfc
                    _, p_vc, t_vc, q_vc = align_prediction_and_truth(
                        cell.genes, vcal_vec, gt_entry["lfc"], gt_entry.get("padj")
                    )
                    if len(p_vc) > 0:
                        cur_gt_vcal_r = _to_finite_float(
                            evaluate_prediction_vs_truth(p_vc, t_vc, q_vc, top_ks=(50,))["top50_pearson_r"]
                        )
                dist = v_obj["dist_vs_tahoe_orig"]
                pair_rows.append({
                    "drug": dname, "cell_idx": cidx, "variant": vname,
                    "variant_group": v_obj["variant_group"],
                    "aromatic_frac": float(d_obj.get("aromatic_frac", 0.0)),
                    "n_chiral_centers": float(d_obj.get("n_chiral_centers", 0.0)),
                    "n_heavy_atoms": float(d_obj.get("n_heavy_atoms", 0.0)),
                    "has_stereocenters": bool(d_obj.get("has_stereocenters", False)),
                    "r_res": round(r_res, 4),
                    "collapse_1_minus_r_res": round(1.0 - r_res, 4),
                    "r_full": round(r_full, 4),
                    "jac100": round(jac, 4),
                    "sign_flip_pct": round(flips, 3),
                    "gt_top50_r": cur_gt_r,
                    "gt_top50_r_vcal": cur_gt_vcal_r,
                    "delta_gt_top50_r": round(cur_gt_r - ref_gt_r, 4) if np.isfinite(cur_gt_r) and np.isfinite(ref_gt_r) else np.nan,
                    **dist,
                })

    df_exp2_summary = pd.DataFrame(pair_rows)
    df_exp2_summary.to_csv(ARTIFACTS_DIR / "exp2_smiles_summary.csv", index=False)
    bpe_root_cause = analyze_bpe_distance_root_cause(
        pair_rows,
        distance_cols=(
            "bpe_norm_lev",
            "bpe_multiset_jaccard",
            "char_norm_lev",
            "tok_len_delta_ratio",
            "aromatic_frac",
            "n_chiral_centers",
        ),
        exclude_exact_matches=True,
        allowed_variant_groups=("exact_isomer",),
    )
    nostereo_chiral = df_exp2_summary[(df_exp2_summary["variant"] == "NoStereo") & (df_exp2_summary["has_stereocenters"])]
    nostereo_achiral = df_exp2_summary[(df_exp2_summary["variant"] == "NoStereo") & (~df_exp2_summary["has_stereocenters"])]
    bpe_root_cause["stereochem_ablation_summary"] = {
        "chiral_drugs_n_rows": int(len(nostereo_chiral)),
        "chiral_mean_r_res": round(float(nostereo_chiral["r_res"].mean()), 4) if len(nostereo_chiral) else None,
        "achiral_drugs_n_rows": int(len(nostereo_achiral)),
        "achiral_mean_r_res": round(float(nostereo_achiral["r_res"].mean()), 4) if len(nostereo_achiral) else None,
    }
    bpe_root_cause["drug_level_inference"] = analyze_bpe_drug_level(
        pair_rows,
        distance_cols=("bpe_norm_lev", "bpe_multiset_jaccard", "char_norm_lev", "tok_len_delta_ratio"),
        target_cols=("collapse_1_minus_r_res", "sign_flip_pct"),
    )
    smiles_lookup = {
        (str(r["drug"]), int(r["cell_idx"]), str(r["variant"])): str(r["smiles"])
        for r in completed.values()
        if "drug" in r and "cell_idx" in r and "variant" in r and "smiles" in r
    }
    dedup_pair_rows = deduplicate_exp2_rows(pair_rows, smiles_map=smiles_lookup)
    bpe_root_cause["drug_level_inference_unique"] = analyze_bpe_drug_level(
        dedup_pair_rows,
        distance_cols=("bpe_norm_lev", "bpe_multiset_jaccard", "char_norm_lev", "tok_len_delta_ratio"),
        target_cols=("collapse_1_minus_r_res", "sign_flip_pct"),
    )
    arom_drugs = [d["drug"] for d in manifest["drugs"] if d.get("has_aromatic_bonds")]
    nonarom_drugs = [d["drug"] for d in manifest["drugs"] if not d.get("has_aromatic_bonds")]
    bpe_root_cause["aromatic_stratification"] = summarize_exp2_aromatic_stratification(
        pair_rows, arom_drugs, nonarom_drugs
    )
    atomic_write_json(ARTIFACTS_DIR / "exp2_bpe_root_cause.json", bpe_root_cause, indent=2)

    print("\\n[표 V2-Exp2. 30종 약물 SMILES 표기 변형별 평균 충실도 & 습식 Top-50 정확도]")
    print(df_exp2_summary.groupby("variant")[["r_res", "r_full", "jac100", "sign_flip_pct", "gt_top50_r", "gt_top50_r_vcal", "bpe_norm_lev"]].mean().round(4).to_string())
    print("\\n[표 V2-Exp2B. BPE 토큰 거리 -> 전사체 붕괴 원인 회귀 요약 (Exact Isomers Only)]")
    rc_only = {k: v for k, v in bpe_root_cause.items() if "__vs__" in k}
    print(pd.DataFrame(rc_only).T.round(4).to_string())
else:
    print(f"[대기] 아직 다른 샤드가 실행 중입니다. 마지막 샤드 완료 시 자동 병합되며, 필요 시 SHARD_IDX=-1(CPU)로 즉시 병합할 수 있습니다.")
'''),
        _code_cell(_build_unassign_cell()),
    ]
    return _wrap_notebook(cells, pkg_hashes, gpu=True, gpu_type=gpu_type)


def build_nb2(
    pkg_sources: Dict[str, str],
    pkg_hashes: Dict[str, str],
    shard_idx: int = 0,
    num_shards: int = 1,
    gpu_type: str = "A100",
) -> Dict[str, Any]:
    """NB2: Tahoe-100M 습식 정답 5대 기준선 벤치마크 + 15종 약물 4-bit NF4 양자화 감사 (샤딩 지원)."""
    cells = [
        _md_cell("""# AuditCell V2 - NB2: Tahoe-100M 습식 정답 5대 기준선 벤치마크 & 15종 양자화 감사

- **권장 런타임**: NVIDIA L4 (24GB) 또는 A100 (40GB-80GB), `max_new_tokens=2048`
- **샤딩 지원**: `SHARD_IDX`, `NUM_SHARDS` 설정으로 L4 병렬 실행 및 자동 병합 가능
- **예상 소요**: A100 약 15-20분 (약 4-5 CU) / L4 단일 약 11-12시간 (L4 4분할 시 탭당 약 3시간)
- **수행 작업**:
  1. **V2-Exp 1**: 30종 약물(`Tahoe_Orig`) + `DMSO` x `n=10` 세포 (`C0-C9`) = 310회 (`bf16`, greedy)
  2. **5대 기준선 정면 비교**: `Zero_Change`, `Mean_Delta_Global`, `CellGemma_Raw`, `CellGemma_Residual`, `CellGemma_VehicleCal`
  3. **V2-Exp 4**: 15종 다양성 약물 `bfloat16` vs 4-bit NF4 동일 GPU 1:1 벤치마크(내부 충실도 + 습식 정답 변화량 동시 측정)"""),
        _code_cell(_build_bootstrap_cell(pkg_sources, pkg_hashes)),
        _code_cell('''!pip install -q -U transformers accelerate safetensors huggingface_hub bitsandbytes
'''),
        _code_cell(f'''# ============================================================
# [NB2-1] 매니페스트·패리티 인증·모델(bf16) 및 Tahoe 디코더 로드
# ============================================================
import gc
import json
import time
import numpy as np
import pandas as pd
import torch
import safetensors.torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from auditcell_v2.checkpoint import (
    AtomicJSONLCheckpointer,
    atomic_write_json,
    get_shard_jsonl_path,
    load_completed_with_shards,
    merge_shards_into_main,
)
from auditcell_v2.config import (
    CORE_V1_DRUGS,
    DEFAULT_MAX_NEW_TOKENS,
    MODEL_ID,
    PINNED_COMMIT_SHA,
)
from auditcell_v2.decoder import build_torch_expression_decoder, reconstruct_expression
from auditcell_v2.ground_truth import (
    compare_five_baselines,
    resolve_cell_line_gt_entry,
    summarize_baseline_comparison,
    summarize_exp1_clamp_sign_mode,
)
from auditcell_v2.inference import (
    load_cellgemma_model_and_tokenizer,
    plan_length_buckets,
    run_batched_generation,
    select_shard_items,
)
from auditcell_v2.metrics import jaccard_signed, residual_pearson_r, sign_flip_rate
from auditcell_v2.prompts import (
    build_cellgemma_prompt,
    build_drug_perturbation_text,
    load_control_cell,
)

SHARD_IDX = {shard_idx}
NUM_SHARDS = {num_shards}

manifest = json.loads((ARTIFACTS_DIR / "v2_experiment_manifest.json").read_text(encoding="utf-8"))
tahoe_gt = json.loads((ARTIFACTS_DIR / "tahoe_pseudobulk_gt.json").read_text(encoding="utf-8"))
parity_doc = json.loads((ARTIFACTS_DIR / "parity_gate.json").read_text(encoding="utf-8"))
CERTIFIED_BS = int(parity_doc["certified_batch_size"])

def hf_json(name: str):
    with open(hf_hub_download(MODEL_ID, name, revision=PINNED_COMMIT_SHA), encoding="utf-8") as f:
        return json.load(f)

controls_all = hf_json("controls_sample.json")
tahoe_md = hf_json("decoders/tahoe/mean_delta_global.json")
dec_cfg = hf_json("decoders/tahoe/config.json")
tahoe_decoder = build_torch_expression_decoder(dec_cfg["input_dim"], dec_cfg["hidden_dims"])
tahoe_decoder.load_state_dict(
    safetensors.torch.load_file(hf_hub_download(MODEL_ID, "decoders/tahoe/model.safetensors", revision=PINNED_COMMIT_SHA))
)
tahoe_decoder.eval()
cells_10 = {{cidx: load_control_cell(controls_all, "tahoe", cidx, tahoe_md) for cidx in range(10)}}

if SHARD_IDX == -1:
    model = None
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=PINNED_COMMIT_SHA)
    print(f"[OK] NB2 병합·요약 전용 모드(SHARD_IDX=-1) 준비 완료.")
else:
    assert torch.cuda.is_available(), "GPU가 연결되지 않았습니다!"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    assert vram_gb >= 20.0, f"NB2는 공식 bfloat16 실행을 위해 20GB 이상 GPU가 필요합니다(현재 {{vram_gb:.1f}}GB)."
    model, tokenizer = load_cellgemma_model_and_tokenizer(use_4bit=False)
    print(f"[OK] NB2 준비 완료 | certified_bs={{CERTIFIED_BS}} | Shard={{SHARD_IDX}}/{{NUM_SHARDS}} | 대상 세포=C0-C9")
'''),
        _code_cell('''# ============================================================
# [NB2-2] V2-Exp 1: 30종 약물 + DMSO x 10세포 (bf16, 2048토큰, greedy, 샤딩 지원)
# ============================================================
exp1_main_path = ARTIFACTS_DIR / "exp1_ground_truth_tahoe.jsonl"
comp1, _ = load_completed_with_shards(exp1_main_path)
exp1_write_path = (
    exp1_main_path
    if (NUM_SHARDS == 1 or SHARD_IDX == -1)
    else get_shard_jsonl_path(exp1_main_path, SHARD_IDX, NUM_SHARDS)
)
cp_exp1 = AtomicJSONLCheckpointer(exp1_write_path)

cond_list = [("DMSO", "DMSO", CORE_V1_DRUGS["DMSO"], "0.05 uM")] + [
    (d["drug"], d["drug_upper"], d["tahoe_orig_smiles"], d.get("default_conc", "5.0 uM")) for d in manifest["drugs"]
]

all_jobs_1 = []
for dname, d_up, smi, conc in cond_list:
    for cidx in range(10):
        rk = f"EXP1|{dname}|C{cidx}|bf16_greedy"
        all_jobs_1.append({
            "run_key": rk, "drug": dname, "drug_upper": d_up,
            "smiles": smi, "conc": conc, "cell_idx": cidx,
            "cell_line": cells_10[cidx].cell_line,
        })

expected_exp1_keys = {j["run_key"] for j in all_jobs_1}
pending_jobs_1 = []
for j in all_jobs_1:
    if j["run_key"] in comp1:
        continue
    cell = cells_10[j["cell_idx"]]
    pert = build_drug_perturbation_text(j["drug"], j["smiles"], j["conc"])
    prompt = build_cellgemma_prompt(pert, cell.genes, cell.ctrl_expr, cell.baseline)
    pending_jobs_1.append({
        **j, "prompt": prompt, "tok_len": len(tokenizer.encode(prompt, add_special_tokens=False)),
    })

my_jobs_1 = select_shard_items(pending_jobs_1, SHARD_IDX, NUM_SHARDS)
print(f"▶ Exp 1 진행 현황: 기존 완료 {len(comp1)}/{len(expected_exp1_keys)}건 | 내 샤드({SHARD_IDX}/{NUM_SHARDS}) {len(my_jobs_1)}건")
if my_jobs_1 and model is not None:
    buckets = plan_length_buckets(my_jobs_1, [j["tok_len"] for j in my_jobs_1], batch_size=CERTIFIED_BS)
    t_start = time.time()
    done_new = 0
    for b_idx, bucket in enumerate(buckets, start=1):
        t0 = time.time()
        prompts = [item["prompt"] for _, item in bucket]
        gens = run_batched_generation(
            model, tokenizer, prompts, do_sample=False, max_new_tokens=DEFAULT_MAX_NEW_TOKENS, seed=42
        )
        recs = []
        for (_, item), (gids, txt) in zip(bucket, gens):
            cell = cells_10[item["cell_idx"]]
            rec = reconstruct_expression(
                txt, cell.genes, cell.ctrl_expr, cell.baseline, tahoe_decoder, input_dim=dec_cfg["input_dim"]
            )
            out = {
                "run_key": item["run_key"],
                "drug": item["drug"],
                "drug_upper": item["drug_upper"],
                "smiles": item["smiles"],
                "conc": item["conc"],
                "cell_idx": item["cell_idx"],
                "cell_line": item["cell_line"],
                "precision": "bfloat16",
                "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
                "n_gen_tokens": len(gids),
                "n_up": len(rec.up),
                "n_dn": len(rec.down),
                "sign_violation_count": rec.sign_violation_count,
                "max_sign_violation": round(rec.max_sign_violation, 6),
                "text": txt,
            }
            recs.append(out)
            comp1[out["run_key"]] = out
        cp_exp1.append_many(recs)
        done_new += len(recs)
        eta = ((time.time() - t_start) / max(done_new, 1)) * (len(my_jobs_1) - done_new) / 60.0
        print(f"   [Shard {SHARD_IDX} Exp1 {b_idx:3d}/{len(buckets)}] +{len(recs)}건 ({time.time() - t0:4.1f}s) | 남은시간 약 {eta:.1f}분")

if exp1_write_path.is_file():
    cp_exp1.compact()
if NUM_SHARDS > 1:
    time.sleep(5)
comp1, _ = load_completed_with_shards(exp1_main_path)
exp1_ready = expected_exp1_keys.issubset(comp1.keys())

dmso_lfcs = {}
dmso_lfcs_clamped = {}
if exp1_ready:
    n_merged_1 = merge_shards_into_main(exp1_main_path)
    print(f"[MERGE] exp1_ground_truth_tahoe.jsonl 통합 봉인 완료 ({n_merged_1}건)")
    for cidx in range(10):
        cell = cells_10[cidx]
        rec_dmso = reconstruct_expression(
            comp1[f"EXP1|DMSO|C{cidx}|bf16_greedy"]["text"],
            cell.genes, cell.ctrl_expr, cell.baseline, tahoe_decoder, input_dim=dec_cfg["input_dim"]
        )
        rec_dmso_c = reconstruct_expression(
            comp1[f"EXP1|DMSO|C{cidx}|bf16_greedy"]["text"],
            cell.genes, cell.ctrl_expr, cell.baseline, tahoe_decoder, input_dim=dec_cfg["input_dim"], clamp_sign=True
        )
        dmso_lfcs[cidx] = rec_dmso.pred_lfc
        dmso_lfcs_clamped[cidx] = rec_dmso_c.pred_lfc

    # Raw 예측과 동일한 비음수 클리핑을 적용한 평균 기준선
    clipped_mean_delta = np.mean([cells_10[i].baseline - cells_10[i].ctrl_expr for i in range(10)], axis=0)

    per_drug_scorecards = []
    per_drug_scorecards_clamped = []
    matched_cl_scorecards = []
    cl_alias_map = manifest.get("cell_line_alias_map", {})
    total_top50_slots = 0
    total_decoded_nz_slots = 0
    total_decoded_correct_slots = 0
    total_token_emitted_slots = 0
    zero_floor_clipped_examples = []
    valid_res_drugs = 0
    const_res_drugs = 0
    total_sv_all = 0
    rows_with_sv_all = 0
    max_sv_all = 0.0
    max_sv_key = None

    for rk_sv, row_sv in comp1.items():
        cell_sv = cells_10[int(row_sv["cell_idx"])]
        rec_sv = reconstruct_expression(
            row_sv["text"], cell_sv.genes, cell_sv.ctrl_expr, cell_sv.baseline, tahoe_decoder, input_dim=dec_cfg["input_dim"]
        )
        total_sv_all += rec_sv.sign_violation_count
        if rec_sv.sign_violation_count > 0:
            rows_with_sv_all += 1
        if rec_sv.max_sign_violation > max_sv_all:
            max_sv_all = rec_sv.max_sign_violation
            max_sv_key = rk_sv

    for d_obj in manifest["drugs"]:
        dname = d_obj["drug"]
        d_up = d_obj["drug_upper"]
        gt_pan = tahoe_gt["pan_cell_line"].get(d_up)
        if not gt_pan or not gt_pan.get("lfc"):
            continue
        raw_mat, res_mat, dmso_mat = [], [], []
        raw_mat_c, res_mat_c, dmso_mat_c = [], [], []
        emitted_union = set()
        for cidx in range(10):
            cell = cells_10[cidx]
            txt_d = comp1[f"EXP1|{dname}|C{cidx}|bf16_greedy"]["text"]
            rec = reconstruct_expression(
                txt_d, cell.genes, cell.ctrl_expr, cell.baseline, tahoe_decoder, input_dim=dec_cfg["input_dim"]
            )
            rec_c = reconstruct_expression(
                txt_d, cell.genes, cell.ctrl_expr, cell.baseline, tahoe_decoder, input_dim=dec_cfg["input_dim"], clamp_sign=True
            )
            raw_mat.append(rec.pred_lfc)
            res_mat.append(rec.res_lfc)
            dmso_mat.append(dmso_lfcs[cidx])
            raw_mat_c.append(rec_c.pred_lfc)
            res_mat_c.append(rec_c.res_lfc)
            dmso_mat_c.append(dmso_lfcs_clamped[cidx])
            emitted_union.update(rec.up)
            emitted_union.update(rec.down)

            cl_map = tahoe_gt.get("by_cell_line", {}).get(d_up, {})
            matched_cl_key, cl_entry = resolve_cell_line_gt_entry(cell.cell_line, cl_map, alias_map=cl_alias_map)
            if cl_entry and cl_entry.get("lfc"):
                sc_cl = compare_five_baselines(
                    cell.genes, cl_entry["lfc"], cell.mean_vec,
                    rec.pred_lfc, rec.res_lfc, dmso_lfcs[cidx],
                    padj_map=cl_entry.get("padj"),
                    clipped_mean_delta_vec=cell.baseline - cell.ctrl_expr,
                )
                matched_cl_scorecards.append({
                    "drug": dname, "cell_idx": cidx,
                    "cell_line": cell.cell_line, "matched_gt_cell_line": matched_cl_key,
                    **sc_cl,
                })

        sc_pan = compare_five_baselines(
            cells_10[0].genes,
            gt_pan["lfc"],
            cells_10[0].mean_vec,
            np.mean(raw_mat, axis=0),
            np.mean(res_mat, axis=0),
            np.mean(dmso_mat, axis=0),
            padj_map=gt_pan.get("padj"),
            clipped_mean_delta_vec=clipped_mean_delta,
        )
        sc_pan_c = compare_five_baselines(
            cells_10[0].genes,
            gt_pan["lfc"],
            cells_10[0].mean_vec,
            np.mean(raw_mat_c, axis=0),
            np.mean(res_mat_c, axis=0),
            np.mean(dmso_mat_c, axis=0),
            padj_map=gt_pan.get("padj"),
            clipped_mean_delta_vec=clipped_mean_delta,
        )

        truth_up = {str(k).upper(): float(v) for k, v in gt_pan["lfc"].items() if v is not None and np.isfinite(float(v))}
        common_genes = [g for g in cells_10[0].genes if g in truth_up]
        t_vals = np.array([truth_up[g] for g in common_genes], dtype=np.float64)
        top50_idx = np.argsort(-np.abs(t_vals), kind="stable")[: min(50, len(common_genes))]
        top50_genes = [common_genes[i] for i in top50_idx]
        n_tok_emitted = sum(1 for g in top50_genes if g in emitted_union)
        mean_res_arr = np.mean(res_mat, axis=0)
        g2i_e1 = {g: idx_g for idx_g, g in enumerate(cells_10[0].genes)}
        for g_t50 in top50_genes:
            if g_t50 in emitted_union and abs(float(mean_res_arr[g2i_e1[g_t50]])) <= 1e-12:
                zero_floor_clipped_examples.append(f"{dname}:{g_t50}")

        res_m = sc_pan["CellGemma_Residual"]
        total_top50_slots += int(res_m["top50_n"])
        total_decoded_nz_slots += int(res_m["top50_coverage_n"])
        if res_m["top50_emitted_dir_acc_pct"] is not None:
            total_decoded_correct_slots += int(round(res_m["top50_coverage_n"] * res_m["top50_emitted_dir_acc_pct"] / 100.0))
        total_token_emitted_slots += int(n_tok_emitted)
        if res_m["top50_is_constant_pred"]:
            const_res_drugs += 1
        else:
            valid_res_drugs += 1

        per_drug_scorecards.append({
            "drug": dname,
            "reference_cell_line": "ACH-000681",
            "top50_token_emitted_n": int(n_tok_emitted),
            **sc_pan,
        })
        per_drug_scorecards_clamped.append({"drug": dname, "reference_cell_line": "ACH-000681", **sc_pan_c})

    win_vs_md = summarize_baseline_comparison(per_drug_scorecards, "CellGemma_VehicleCal", "Mean_Delta_Global", "top50_pearson_r")
    win_vs_raw = summarize_baseline_comparison(per_drug_scorecards, "CellGemma_VehicleCal", "CellGemma_Raw", "top50_pearson_r")
    win_raw_md = summarize_baseline_comparison(per_drug_scorecards, "CellGemma_Raw", "Mean_Delta_Global", "top50_pearson_r")
    win_raw_md_clip = summarize_baseline_comparison(per_drug_scorecards, "CellGemma_Raw", "Mean_Delta_Global_Clipped", "top50_pearson_r")
    win_res_strict_md = summarize_baseline_comparison(per_drug_scorecards, "CellGemma_Residual", "Mean_Delta_Global", "top50_pearson_r_strict")

    sparsity_audit = {
        "n_drugs_total": len(per_drug_scorecards),
        "n_drugs_residual_valid_top50": valid_res_drugs,
        "n_drugs_residual_constant_zero_top50": const_res_drugs,
        "top50_total_slots": total_top50_slots,
        "top50_token_emitted_slots": total_token_emitted_slots,
        "top50_token_emitted_pct": round(100.0 * total_token_emitted_slots / max(1, total_top50_slots), 3),
        "top50_decoded_nonzero_slots": total_decoded_nz_slots,
        "top50_decoded_coverage_pct": round(100.0 * total_decoded_nz_slots / max(1, total_top50_slots), 3),
        "top50_decoded_correct_sign_slots": total_decoded_correct_slots,
        "top50_conditional_emitted_dir_acc_pct": round(100.0 * total_decoded_correct_slots / max(1, total_decoded_nz_slots), 3),
        "top50_full_dir_score_pct": round(100.0 * total_decoded_correct_slots / max(1, total_top50_slots), 3),
        "zero_floor_clipped_emitted_note": (
            f"{', '.join(zero_floor_clipped_examples)} emitted in Top-50 but decoded residual clipped to 0.0 by max(0, ctrl + delta)."
            if zero_floor_clipped_examples
            else "none (0 Top-50 emitted tokens clipped to 0.0)."
        ),
    }
    sign_violation_audit = {
        "n_rows": len(comp1),
        "n_rows_with_violation": rows_with_sv_all,
        "total_sign_violations": total_sv_all,
        "max_sign_violation": round(float(max_sv_all), 6),
        "max_sign_violation_run_key": max_sv_key,
    }
    clamp_sign_sensitivity = {
        "clamp_false": summarize_exp1_clamp_sign_mode(per_drug_scorecards),
        "clamp_true": summarize_exp1_clamp_sign_mode(per_drug_scorecards_clamped),
    }

    atomic_write_json(
        ARTIFACTS_DIR / "exp1_baseline_scorecard.json",
        {
            "n_drugs": len(per_drug_scorecards),
            "reference_cell_line": "ACH-000681 (A549)",
            "n_exact_cell_line_matches": len(matched_cl_scorecards),
            "win_vehiclecal_vs_mean_delta_top50_r": win_vs_md,
            "win_vehiclecal_vs_raw_top50_r": win_vs_raw,
            "win_raw_vs_mean_delta_top50_r": win_raw_md,
            "win_raw_vs_mean_delta_clipped_top50_r": win_raw_md_clip,
            "win_residual_strict_vs_mean_delta_top50_r": win_res_strict_md,
            "sparsity_audit": sparsity_audit,
            "sign_violation_audit": sign_violation_audit,
            "clamp_sign_sensitivity": clamp_sign_sensitivity,
            "per_drug_pan_cell_line": per_drug_scorecards,
            "exact_cell_line_matched": matched_cl_scorecards,
        },
        indent=2,
    )
    print("\\n[표 V2-Exp1. 30종 약물 습식 정답(Top-50 DEG) 대비 5대 기준선 비교]")
    print("Raw vs Mean_Delta (Unclipped)  :", win_raw_md)
    print("Raw vs Mean_Delta (Clipped)    :", win_raw_md_clip)
    print("VehicleCal vs Mean_Delta_Global:", win_vs_md)
    print("Residual(strict) vs Mean_Delta :", win_res_strict_md)
    print("Sparsity Audit                 :", sparsity_audit)
    print("Sign-Violation Audit           :", sign_violation_audit)
else:
    print(f"[대기] Exp 1 현재 {len(comp1)}/{len(expected_exp1_keys)}건 완료. 모든 샤드 완료 시 자동 병합됩니다.")
'''),
        _code_cell('''# ============================================================
# [NB2-3] V2-Exp 4: 확장 15종 약물 공식 bf16 vs 4-bit NF4 1:1 벤치마크
# ============================================================
cp_exp4 = AtomicJSONLCheckpointer(ARTIFACTS_DIR / "exp4_quantization_15drugs.jsonl")
comp4 = cp_exp4.load_completed()

quant_drugs = manifest["drugs"][:15]
dmso_q4_key = "EXP4|DMSO|C4|4bit_greedy"
remaining_q = [d for d in quant_drugs if f"EXP4|{d['drug']}|C4|4bit_greedy" not in comp4]
need_dmso_q4 = dmso_q4_key not in comp4

if (remaining_q or need_dmso_q4) and exp1_ready and (NUM_SHARDS == 1 or SHARD_IDX == 0) and model is not None:
    print(f"▶ Exp 4: bf16 모델 언로드 -> 4-bit NF4 로드 후 {len(remaining_q)}종 약물(+DMSO) 추론 시작...")
    del model
    gc.collect()
    torch.cuda.empty_cache()
    model_4bit, tokenizer_4bit = load_cellgemma_model_and_tokenizer(use_4bit=True)

    cell4 = cells_10[4]
    if need_dmso_q4:
        dmso_pert = build_drug_perturbation_text("DMSO", CORE_V1_DRUGS["DMSO"], "0.05 uM")
        dmso_prompt = build_cellgemma_prompt(dmso_pert, cell4.genes, cell4.ctrl_expr, cell4.baseline)
        (gids_dmso4, txt_dmso4), = run_batched_generation(
            model_4bit, tokenizer_4bit, [dmso_prompt], do_sample=False, max_new_tokens=DEFAULT_MAX_NEW_TOKENS, seed=42
        )
        dmso_q4_row = {
            "run_key": dmso_q4_key, "drug": "DMSO", "cell_idx": 4,
            "n_gen_tokens_4bit": len(gids_dmso4), "text_4bit": txt_dmso4,
        }
        cp_exp4.append_record(dmso_q4_row)
        comp4[dmso_q4_key] = dmso_q4_row

    rec_dmso4 = reconstruct_expression(
        comp4[dmso_q4_key]["text_4bit"], cell4.genes, cell4.ctrl_expr, cell4.baseline, tahoe_decoder, input_dim=dec_cfg["input_dim"]
    )
    for idx, d_obj in enumerate(remaining_q, start=1):
        dname = d_obj["drug"]
        pert = build_drug_perturbation_text(dname, d_obj["tahoe_orig_smiles"], d_obj.get("default_conc", "5.0 uM"))
        prompt = build_cellgemma_prompt(pert, cell4.genes, cell4.ctrl_expr, cell4.baseline)
        (gids4, txt4), = run_batched_generation(
            model_4bit, tokenizer_4bit, [prompt], do_sample=False, max_new_tokens=DEFAULT_MAX_NEW_TOKENS, seed=42
        )
        rec4 = reconstruct_expression(
            txt4, cell4.genes, cell4.ctrl_expr, cell4.baseline, tahoe_decoder, input_dim=dec_cfg["input_dim"]
        )
        bf_txt = comp1[f"EXP1|{dname}|C4|bf16_greedy"]["text"]
        rec_bf = reconstruct_expression(
            bf_txt, cell4.genes, cell4.ctrl_expr, cell4.baseline, tahoe_decoder, input_dim=dec_cfg["input_dim"]
        )
        gt_pan = tahoe_gt["pan_cell_line"].get(d_obj["drug_upper"])
        gt_bf_r = gt_q4_r = gt_bf_vcal_r = gt_q4_vcal_r = np.nan
        if gt_pan and gt_pan.get("lfc"):
            sc_bf = compare_five_baselines(cell4.genes, gt_pan["lfc"], cell4.mean_vec, rec_bf.pred_lfc, rec_bf.res_lfc, dmso_lfcs[4], gt_pan.get("padj"))
            sc_q4 = compare_five_baselines(cell4.genes, gt_pan["lfc"], cell4.mean_vec, rec4.pred_lfc, rec4.res_lfc, rec_dmso4.pred_lfc, gt_pan.get("padj"))
            gt_bf_r = sc_bf["CellGemma_Raw"]["top50_pearson_r"]
            gt_q4_r = sc_q4["CellGemma_Raw"]["top50_pearson_r"]
            gt_bf_vcal_r = sc_bf["CellGemma_VehicleCal"]["top50_pearson_r"]
            gt_q4_vcal_r = sc_q4["CellGemma_VehicleCal"]["top50_pearson_r"]

        row = {
            "run_key": f"EXP4|{dname}|C4|4bit_greedy",
            "drug": dname,
            "cell_idx": 4,
            "r_res_bf16_vs_4bit": round(residual_pearson_r(rec_bf.res_lfc, rec4.res_lfc), 4),
            "r_full_bf16_vs_4bit": round(residual_pearson_r(rec_bf.pred_lfc, rec4.pred_lfc), 4),
            "jac100": round(jaccard_signed(rec_bf.up, rec_bf.down, rec4.up, rec4.down, k=100), 4),
            "sign_flip_pct": round(sign_flip_rate(rec_bf.up, rec_bf.down, rec4.up, rec4.down), 3),
            "gt_top50_r_bf16": gt_bf_r,
            "gt_top50_r_4bit": gt_q4_r,
            "gt_top50_r_vcal_bf16": gt_bf_vcal_r,
            "gt_top50_r_vcal_4bit": gt_q4_vcal_r,
            "n_gen_tokens_4bit": len(gids4),
            "text_4bit": txt4,
        }
        cp_exp4.append_record(row)
        comp4[row["run_key"]] = row
        print(f"   [Exp4 {idx:2d}/{len(remaining_q)}] {dname:18s} | r_res={row['r_res_bf16_vs_4bit']:.4f} | flip={row['sign_flip_pct']:.2f}%")

if exp1_ready:
    cp_exp4.compact()
    df_q4 = pd.DataFrame([r for r in comp4.values() if r.get("drug") != "DMSO"])
    if not df_q4.empty:
        print("\\n[표 V2-Exp4. 15종 약물 공식 bf16 vs 4-bit NF4 벤치마크 요약]")
        print(df_q4[["drug", "r_res_bf16_vs_4bit", "r_full_bf16_vs_4bit", "jac100", "sign_flip_pct", "gt_top50_r_bf16", "gt_top50_r_4bit", "gt_top50_r_vcal_bf16", "gt_top50_r_vcal_4bit"]].to_string(index=False))
else:
    print("[대기] Exp 4는 Exp 1 전체 샤드 완료 후 실행됩니다.")
'''),
        _code_cell(_build_unassign_cell()),
    ]
    return _wrap_notebook(cells, pkg_hashes, gpu=True, gpu_type=gpu_type)


def build_nb3(
    pkg_sources: Dict[str, str],
    pkg_hashes: Dict[str, str],
    shard_idx: int = 0,
    num_shards: int = 1,
    gpu_type: str = "A100",
) -> Dict[str, Any]:
    """NB3: n=100 공식 bf16 2048토큰 약물 재창출 + K562 CRISPR 습식 정답 & KG 절제 감사 (샤딩 지원)."""
    cells = [
        _md_cell("""# AuditCell V2 - NB3: `n=100` 공식 `bf16` 약물 재창출 재검증 & K562 CRISPR 확장 감사

- **권장 런타임**: NVIDIA A100 권장 (L4 병렬 샤딩 가능), 공식 `bfloat16`, `max_new_tokens=2048`
- **예상 소요 (`N_CELLS=100`)**: A100 4분할 시 탭당 약 4-5시간 / L4 4분할 시 탭당 약 8-9시간
- **수행 작업**:
  1. **V2-Exp 3A**: 6개 고정 조건(`DMSO_0.05`, `Simva_0.05/0.5/5.0`, `Niclo_5.0`, `Cele_5.0`) x **`N_CELLS=100` 세포** (`bf16`, 2048토큰, greedy 600회 + `C0-C9` `temp=0.7` 확률 대조 60회)
  2. **V2-Exp 3B**: K562 CRISPR 12개 표적(`KG` vs `NoKG`) + `CRISPR_NTC` + `CRISPR_FakeGene` x `N_K562_CELLS=10` 세포 = 260회 (`bf16`, 2048토큰)"""),
        _code_cell(_build_bootstrap_cell(pkg_sources, pkg_hashes)),
        _code_cell('''!pip install -q -U transformers accelerate safetensors huggingface_hub
'''),
        _code_cell(f'''# ============================================================
# [NB3-1] 설정 및 모델(bf16) + tahoe/k562 디코더 로드
# ============================================================
import json
import time
import numpy as np
import pandas as pd
import torch
import safetensors.torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from auditcell_v2.checkpoint import (
    AtomicJSONLCheckpointer,
    atomic_write_json,
    get_shard_jsonl_path,
    load_completed_with_shards,
    merge_shards_into_main,
)
from auditcell_v2.config import (
    DEFAULT_MAX_NEW_TOKENS,
    MODEL_ID,
    PATHWAY_MODULES,
    PINNED_COMMIT_SHA,
    REPURPOSING_CONDITIONS_6,
    REPURPOSING_HYPOTHESIS_TESTS,
)
from auditcell_v2.decoder import build_torch_expression_decoder, reconstruct_expression
from auditcell_v2.ground_truth import (
    align_prediction_and_truth,
    compare_five_baselines,
    evaluate_prediction_vs_truth,
)
from auditcell_v2.inference import (
    load_cellgemma_model_and_tokenizer,
    plan_length_buckets,
    run_batched_generation,
    select_shard_items,
)
from auditcell_v2.metrics import (
    compute_pathway_scores,
    cosine_sim,
    jaccard_signed,
    residual_pearson_r,
    sign_flip_rate,
)
from auditcell_v2.prompts import (
    build_cellgemma_prompt,
    build_crispr_perturbation_text,
    build_drug_perturbation_text,
    load_control_cell,
)
from auditcell_v2.stats import run_hypothesis_battery, run_stratified_paired_analysis

SHARD_IDX = {shard_idx}
NUM_SHARDS = {num_shards}
N_CELLS = 100
N_K562_CELLS = 10
RUN_STOCHASTIC_N10 = True

manifest = json.loads((ARTIFACTS_DIR / "v2_experiment_manifest.json").read_text(encoding="utf-8"))
k562_gt = json.loads((ARTIFACTS_DIR / "k562_replogle_gt.json").read_text(encoding="utf-8"))
parity_doc = json.loads((ARTIFACTS_DIR / "parity_gate.json").read_text(encoding="utf-8"))
CERTIFIED_BS = int(parity_doc["certified_batch_size"])

def hf_json(name: str):
    with open(hf_hub_download(MODEL_ID, name, revision=PINNED_COMMIT_SHA), encoding="utf-8") as f:
        return json.load(f)

def load_dec(name: str):
    cfg = hf_json(f"decoders/{{name}}/config.json")
    dec = build_torch_expression_decoder(cfg["input_dim"], cfg["hidden_dims"])
    dec.load_state_dict(
        safetensors.torch.load_file(hf_hub_download(MODEL_ID, f"decoders/{{name}}/model.safetensors", revision=PINNED_COMMIT_SHA))
    )
    dec.eval()
    md = hf_json(f"decoders/{{name}}/mean_delta_global.json")
    return dec, md, cfg["input_dim"]

controls_all = hf_json("controls_sample.json")
tahoe_dec, tahoe_md, tahoe_in_dim = load_dec("tahoe")
k562_dec, k562_md, k562_in_dim = load_dec("k562")

N_CELLS = min(N_CELLS, len(controls_all["tahoe"]["cells"]))
N_K562_CELLS = min(N_K562_CELLS, len(controls_all["k562"]["cells"]))
tahoe_cells = {{i: load_control_cell(controls_all, "tahoe", i, tahoe_md) for i in range(N_CELLS)}}
k562_cells = {{i: load_control_cell(controls_all, "k562", i, k562_md) for i in range(N_K562_CELLS)}}

if SHARD_IDX == -1:
    model = None
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=PINNED_COMMIT_SHA)
    print(f"[OK] NB3 병합·요약 전용 모드(SHARD_IDX=-1) 준비 완료.")
else:
    assert torch.cuda.is_available(), "GPU가 연결되지 않았습니다!"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    assert vram_gb >= 20.0, f"NB3는 공식 bfloat16 실행을 위해 20GB 이상 GPU가 필요합니다(현재 {{vram_gb:.1f}}GB)."
    model, tokenizer = load_cellgemma_model_and_tokenizer(use_4bit=False)
    print(f"[OK] NB3 준비 완료 | N_CELLS={{N_CELLS}} | N_K562_CELLS={{N_K562_CELLS}} | certified_bs={{CERTIFIED_BS}} | Shard={{SHARD_IDX}}/{{NUM_SHARDS}}")
'''),
        _code_cell('''# ============================================================
# [NB3-2] V2-Exp 3A: n=100 공식 bf16 2048토큰 약물 재창출 코호트 (샤딩 지원)
# ============================================================
exp3a_main_path = ARTIFACTS_DIR / "exp3a_repurposing_n100.jsonl"
comp_3a, _ = load_completed_with_shards(exp3a_main_path)
exp3a_write_path = (
    exp3a_main_path
    if (NUM_SHARDS == 1 or SHARD_IDX == -1)
    else get_shard_jsonl_path(exp3a_main_path, SHARD_IDX, NUM_SHARDS)
)
cp_3a = AtomicJSONLCheckpointer(exp3a_write_path)

expected_3a_keys = set()
all_3a_greedy = []
for cidx in range(N_CELLS):
    cell = tahoe_cells[cidx]
    for cond_tag, dname, smi, conc in REPURPOSING_CONDITIONS_6:
        rk = f"EXP3A|{cond_tag}|C{cidx}|greedy"
        expected_3a_keys.add(rk)
        all_3a_greedy.append({
            "run_key": rk, "cond": cond_tag, "drug": dname, "conc": conc,
            "smi": smi, "cell_idx": cidx, "cell_id": cell.cell_id, "cell_line": cell.cell_line,
            "decode_mode": "greedy", "seed": 42,
        })

# 전체 목록을 먼저 고정 분할한 뒤 완료된 항목만 제외해 샤드 간 인덱스 밀림 방지
my_all_3a_greedy = select_shard_items(all_3a_greedy, SHARD_IDX, NUM_SHARDS)
my_3a_greedy = []
for job in my_all_3a_greedy:
    if job["run_key"] in comp_3a:
        continue
    cell = tahoe_cells[job["cell_idx"]]
    pert = build_drug_perturbation_text(job["drug"], job["smi"], job["conc"])
    prompt = build_cellgemma_prompt(pert, cell.genes, cell.ctrl_expr, cell.baseline)
    my_3a_greedy.append({
        **job,
        "prompt": prompt,
        "tok_len": len(tokenizer.encode(prompt, add_special_tokens=False)),
    })
print(f"▶ Exp 3A (Greedy): 기존 완료 {len(comp_3a)}/{len(expected_3a_keys)}건 | 내 샤드({SHARD_IDX}/{NUM_SHARDS}) 남은 작업 {len(my_3a_greedy)}/{len(my_all_3a_greedy)}건")
if my_3a_greedy and model is not None:
    buckets = plan_length_buckets(my_3a_greedy, [j["tok_len"] for j in my_3a_greedy], batch_size=CERTIFIED_BS)
    t_start = time.time()
    done_new = 0
    for b_idx, bucket in enumerate(buckets, start=1):
        t0 = time.time()
        prompts = [item["prompt"] for _, item in bucket]
        gens = run_batched_generation(
            model, tokenizer, prompts, do_sample=False, max_new_tokens=DEFAULT_MAX_NEW_TOKENS, seed=42
        )
        recs = []
        for (_, item), (gids, txt) in zip(bucket, gens):
            cell = tahoe_cells[item["cell_idx"]]
            rec = reconstruct_expression(
                txt, cell.genes, cell.ctrl_expr, cell.baseline, tahoe_dec, input_dim=tahoe_in_dim
            )
            scores = compute_pathway_scores(rec.pred_lfc, cell.genes, PATHWAY_MODULES)
            out = {
                "run_key": item["run_key"],
                "cond": item["cond"],
                "drug": item["drug"],
                "conc": item["conc"],
                "cell_idx": item["cell_idx"],
                "cell_id": item["cell_id"],
                "cell_line": item["cell_line"],
                "decode_mode": "greedy",
                "precision": "bfloat16",
                "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
                "n_gen_tokens": len(gids),
                "n_res": len(rec.up) + len(rec.down),
                "sign_violation_count": rec.sign_violation_count,
                "max_sign_violation": round(rec.max_sign_violation, 6),
                "B2M_Hit": "+B2M" if "B2M" in rec.up else ("-B2M" if "B2M" in rec.down else "0"),
                "HLAB_Hit": "+HLA-B" if "HLA-B" in rec.up else ("-HLA-B" if "HLA-B" in rec.down else "0"),
                **{k: round(float(v), 6) for k, v in scores.items()},
                "text": txt,
            }
            recs.append(out)
            comp_3a[out["run_key"]] = out
        cp_3a.append_many(recs)
        done_new += len(recs)
        eta = ((time.time() - t_start) / max(done_new, 1)) * (len(my_3a_greedy) - done_new) / 60.0
        if b_idx % 5 == 0 or b_idx == len(buckets):
            print(f"   [Shard {SHARD_IDX} Exp3A {b_idx:3d}/{len(buckets)}] +{done_new}/{len(my_3a_greedy)} ({time.time() - t0:4.1f}s) | 남은시간 약 {eta:.1f}분")

if RUN_STOCHASTIC_N10:
    all_stoch_3a = []
    for cidx in range(min(10, N_CELLS)):
        cell = tahoe_cells[cidx]
        for cond_tag, dname, smi, conc in REPURPOSING_CONDITIONS_6:
            rk = f"EXP3A|{cond_tag}|C{cidx}|temp0.7_seed{42 + cidx}"
            expected_3a_keys.add(rk)
            all_stoch_3a.append({
                "run_key": rk, "cond": cond_tag, "drug": dname, "conc": conc,
                "smi": smi, "cell_idx": cidx, "cell_id": cell.cell_id, "cell_line": cell.cell_line,
                "seed": 42 + cidx,
            })
    my_all_stoch_3a = select_shard_items(all_stoch_3a, SHARD_IDX, NUM_SHARDS)
    my_stoch_3a = []
    for job in my_all_stoch_3a:
        if job["run_key"] in comp_3a:
            continue
        cell = tahoe_cells[job["cell_idx"]]
        pert = build_drug_perturbation_text(job["drug"], job["smi"], job["conc"])
        prompt = build_cellgemma_prompt(pert, cell.genes, cell.ctrl_expr, cell.baseline)
        my_stoch_3a.append({**job, "prompt": prompt})
    print(f"▶ Exp 3A (Stochastic temp=0.7, n=10 대조): 내 샤드({SHARD_IDX}/{NUM_SHARDS}) 남은 작업 {len(my_stoch_3a)}/{len(my_all_stoch_3a)}건")
    if my_stoch_3a and model is not None:
        t_st3a = time.time()
        for idx, item in enumerate(my_stoch_3a, start=1):
            (gids, txt), = run_batched_generation(
                model, tokenizer, [item["prompt"]], do_sample=True, temperature=0.7,
                max_new_tokens=DEFAULT_MAX_NEW_TOKENS, seed=item["seed"]
            )
            cell = tahoe_cells[item["cell_idx"]]
            rec = reconstruct_expression(
                txt, cell.genes, cell.ctrl_expr, cell.baseline, tahoe_dec, input_dim=tahoe_in_dim
            )
            scores = compute_pathway_scores(rec.pred_lfc, cell.genes, PATHWAY_MODULES)
            out = {
                "run_key": item["run_key"], "cond": item["cond"], "drug": item["drug"], "conc": item["conc"],
                "cell_idx": item["cell_idx"], "cell_id": item["cell_id"], "cell_line": item["cell_line"],
                "decode_mode": "temp0.7", "precision": "bfloat16", "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
                "n_gen_tokens": len(gids), "n_res": len(rec.up) + len(rec.down),
                "sign_violation_count": rec.sign_violation_count,
                "max_sign_violation": round(rec.max_sign_violation, 6),
                "B2M_Hit": "+B2M" if "B2M" in rec.up else ("-B2M" if "B2M" in rec.down else "0"),
                "HLAB_Hit": "+HLA-B" if "HLA-B" in rec.up else ("-HLA-B" if "HLA-B" in rec.down else "0"),
                **{k: round(float(v), 6) for k, v in scores.items()},
                "text": txt,
            }
            cp_3a.append_record(out)
            comp_3a[out["run_key"]] = out
            if idx % 10 == 0 or idx == len(my_stoch_3a):
                eta_s3 = ((time.time() - t_st3a) / idx) * (len(my_stoch_3a) - idx) / 60.0
                print(f"   [Shard {SHARD_IDX} Exp3A-Stoch {idx:2d}/{len(my_stoch_3a)}] {item['cond']} C{item['cell_idx']} | 남은시간 약 {eta_s3:.1f}분")

if exp3a_write_path.is_file():
    cp_3a.compact()
if NUM_SHARDS > 1:
    time.sleep(5)
comp_3a, _ = load_completed_with_shards(exp3a_main_path)
if expected_3a_keys.issubset(comp_3a.keys()):
    n_merged_3a = merge_shards_into_main(exp3a_main_path)
    print(f"[MERGE] exp3a_repurposing_n100.jsonl 통합 봉인 완료 ({n_merged_3a}건)")
    greedy_rows = [r for r in comp_3a.values() if r.get("decode_mode") == "greedy"]
    stats_3a = run_hypothesis_battery(greedy_rows, REPURPOSING_HYPOTHESIS_TESTS)
    strata_b2m = run_stratified_paired_analysis(greedy_rows, "cell_line", "Simva_5.0", "Simva_0.5", "B2M")
    print("\\n[표 V2-Exp3A. n=100 공식 bf16 2048토큰 대응표본 통계 검정]")
    print(pd.DataFrame(stats_3a)[["comparison", "metric", "n", "delta_mean", "cohens_dz", "n_neg", "n_pos", "wilcoxon_p", "bh_fdr"]].to_string(index=False))
    if strata_b2m:
        print("\\n[표 V2-Exp3A-STRATA. 세포주별 Simvastatin 5.0 vs 0.5 uM B2M 층화 분석]")
        print(pd.DataFrame(strata_b2m).to_string(index=False))
else:
    print(f"[대기] Exp 3A 현재 {len(comp_3a)}/{len(expected_3a_keys)}건 완료. 모든 샤드 완료 시 자동 병합됩니다.")
'''),
        _code_cell('''# ============================================================
# [NB3-3] V2-Exp 3B: K562 CRISPR 12표적(KG vs NoKG) + 2비활성 대조 x 10세포 (샤딩 지원)
# ============================================================
exp3b_main_path = ARTIFACTS_DIR / "exp3b_k562_crispr.jsonl"
comp_3b, _ = load_completed_with_shards(exp3b_main_path)
exp3b_write_path = (
    exp3b_main_path
    if (NUM_SHARDS == 1 or SHARD_IDX == -1)
    else get_shard_jsonl_path(exp3b_main_path, SHARD_IDX, NUM_SHARDS)
)
cp_3b = AtomicJSONLCheckpointer(exp3b_write_path)

crispr_conds = []
for tgt in manifest["k562_targets"]:
    g = tgt["gene"]
    crispr_conds.append((f"{g}_KG", g, "KG", build_crispr_perturbation_text(tgt["kg_sentence"])))
    crispr_conds.append((f"{g}_NoKG", g, "NoKG", build_crispr_perturbation_text(g)))
crispr_conds.append(("CRISPR_NTC", "NTC", "Null", build_crispr_perturbation_text("Non-Targeting Control")))
crispr_conds.append(("CRISPR_FakeGene", "FAKEGENE999", "Null", build_crispr_perturbation_text("FAKEGENE999. This is a nonexistent inert control target.")))

expected_3b_keys = set()
all_3b = []
for cidx in range(N_K562_CELLS):
    for cname, tgene, cgroup, ptext in crispr_conds:
        rk = f"EXP3B|{cname}|K562_C{cidx}|greedy"
        expected_3b_keys.add(rk)
        all_3b.append({
            "run_key": rk, "cond": cname, "target_gene": tgene, "cond_group": cgroup,
            "ptext": ptext, "cell_idx": cidx,
        })

# K562 CRISPR 목록도 고정 분할 후 미완료 항목만 필터링
my_all_3b = select_shard_items(all_3b, SHARD_IDX, NUM_SHARDS)
my_3b = []
for job in my_all_3b:
    if job["run_key"] in comp_3b:
        continue
    cell = k562_cells[job["cell_idx"]]
    prompt = build_cellgemma_prompt(job["ptext"], cell.genes, cell.ctrl_expr, cell.baseline)
    my_3b.append({
        **job,
        "prompt": prompt,
        "tok_len": len(tokenizer.encode(prompt, add_special_tokens=False)),
    })
print(f"▶ Exp 3B (K562 CRISPR): 기존 완료 {len(comp_3b)}/{len(expected_3b_keys)}건 | 내 샤드({SHARD_IDX}/{NUM_SHARDS}) 남은 작업 {len(my_3b)}/{len(my_all_3b)}건")
if my_3b and model is not None:
    buckets_3b = plan_length_buckets(my_3b, [j["tok_len"] for j in my_3b], batch_size=CERTIFIED_BS)
    for b_idx, bucket in enumerate(buckets_3b, start=1):
        prompts = [item["prompt"] for _, item in bucket]
        gens = run_batched_generation(
            model, tokenizer, prompts, do_sample=False, max_new_tokens=DEFAULT_MAX_NEW_TOKENS, seed=42
        )
        recs = []
        for (_, item), (gids, txt) in zip(bucket, gens):
            cell = k562_cells[item["cell_idx"]]
            rec = reconstruct_expression(
                txt, cell.genes, cell.ctrl_expr, cell.baseline, k562_dec, input_dim=k562_in_dim
            )
            g2i = {g: i for i, g in enumerate(cell.genes)}
            tgene = item["target_gene"]
            gt_entry = k562_gt.get("targets", {}).get(tgene)
            gt_metrics = {}
            if gt_entry and gt_entry.get("lfc"):
                _, p_al, t_al, _ = align_prediction_and_truth(cell.genes, rec.pred_lfc, gt_entry["lfc"])
                if len(p_al) > 0:
                    gt_metrics = evaluate_prediction_vs_truth(p_al, t_al, top_ks=(50, 100))
            out = {
                "run_key": item["run_key"],
                "cond": item["cond"],
                "target_gene": tgene,
                "cond_group": item["cond_group"],
                "cell_idx": item["cell_idx"],
                "n_gen_tokens": len(gids),
                "n_res": len(rec.up) + len(rec.down),
                "sign_violation_count": rec.sign_violation_count,
                "max_sign_violation": round(rec.max_sign_violation, 6),
                "cos_mean_delta": round(cosine_sim(rec.pred_lfc, cell.mean_vec), 4),
                "l2_vs_md": round(float(np.linalg.norm(rec.pred_lfc) / (np.linalg.norm(cell.mean_vec) + 1e-9)), 4),
                "target_self_lfc": round(float(rec.pred_lfc[g2i[tgene]]), 4) if tgene in g2i else None,
                "gt_metrics_raw": gt_metrics,
                "text": txt,
            }
            recs.append(out)
            comp_3b[out["run_key"]] = out
        cp_3b.append_many(recs)
        if b_idx % 5 == 0 or b_idx == len(buckets_3b):
            print(f"   [Shard {SHARD_IDX} Exp3B {b_idx:3d}/{len(buckets_3b)}] 저장 완료 (샤드 누적)")

if exp3b_write_path.is_file():
    cp_3b.compact()
if NUM_SHARDS > 1:
    time.sleep(5)
comp_3b, _ = load_completed_with_shards(exp3b_main_path)

if expected_3b_keys.issubset(comp_3b.keys()):
    n_merged_3b = merge_shards_into_main(exp3b_main_path)
    print(f"[MERGE] exp3b_k562_crispr.jsonl 통합 봉인 완료 ({n_merged_3b}건)")
    k562_rec_cache = {}
    for rk, rec in comp_3b.items():
        cell = k562_cells[int(rec["cell_idx"])]
        k562_rec_cache[rk] = reconstruct_expression(
            rec["text"], cell.genes, cell.ctrl_expr, cell.baseline, k562_dec, input_dim=k562_in_dim
        )

    df_3b_all = pd.DataFrame(list(comp_3b.values()))
    regime_summary = (
        df_3b_all.groupby("cond_group")[["n_res", "cos_mean_delta", "l2_vs_md"]].mean().round(4).to_dict(orient="index")
        if not df_3b_all.empty
        else {}
    )
    kg_vs_nokg_rows, kg_vs_ntc_rows, k562_gt_scorecards = [], [], []
    for tgt in manifest["k562_targets"]:
        g = tgt["gene"]
        gt_entry = k562_gt.get("targets", {}).get(g)
        kg_mat, kg_res_mat, nokg_mat, nokg_res_mat, ntc_mat = [], [], [], [], []
        for cidx in range(N_K562_CELLS):
            k_kg = f"EXP3B|{g}_KG|K562_C{cidx}|greedy"
            k_no = f"EXP3B|{g}_NoKG|K562_C{cidx}|greedy"
            k_ntc = f"EXP3B|CRISPR_NTC|K562_C{cidx}|greedy"
            if k_kg in k562_rec_cache and k_no in k562_rec_cache:
                r_kg, r_no = k562_rec_cache[k_kg], k562_rec_cache[k_no]
                kg_vs_nokg_rows.append({
                    "r_res": residual_pearson_r(r_kg.res_lfc, r_no.res_lfc),
                    "r_full": residual_pearson_r(r_kg.pred_lfc, r_no.pred_lfc),
                    "jac100": jaccard_signed(r_kg.up, r_kg.down, r_no.up, r_no.down, k=100),
                    "sign_flip_pct": sign_flip_rate(r_kg.up, r_kg.down, r_no.up, r_no.down),
                })
                kg_mat.append(r_kg.pred_lfc)
                kg_res_mat.append(r_kg.res_lfc)
                nokg_mat.append(r_no.pred_lfc)
                nokg_res_mat.append(r_no.res_lfc)
            if k_kg in k562_rec_cache and k_ntc in k562_rec_cache:
                r_kg, r_ntc = k562_rec_cache[k_kg], k562_rec_cache[k_ntc]
                kg_vs_ntc_rows.append({
                    "r_res": residual_pearson_r(r_kg.res_lfc, r_ntc.res_lfc),
                    "r_full": residual_pearson_r(r_kg.pred_lfc, r_ntc.pred_lfc),
                    "jac100": jaccard_signed(r_kg.up, r_kg.down, r_ntc.up, r_ntc.down, k=100),
                })
                ntc_mat.append(r_ntc.pred_lfc)
        if gt_entry and gt_entry.get("lfc") and kg_mat and nokg_mat and ntc_mat:
            c0 = k562_cells[0]
            sc_kg = compare_five_baselines(
                c0.genes, gt_entry["lfc"], c0.mean_vec,
                np.mean(kg_mat, axis=0), np.mean(kg_res_mat, axis=0), np.mean(ntc_mat, axis=0),
                top_ks=(50, 100),
            )
            sc_no = compare_five_baselines(
                c0.genes, gt_entry["lfc"], c0.mean_vec,
                np.mean(nokg_mat, axis=0), np.mean(nokg_res_mat, axis=0), np.mean(ntc_mat, axis=0),
                top_ks=(50, 100),
            )
            k562_gt_scorecards.append({
                "target_gene": g,
                "Zero_Change": sc_kg["Zero_Change"],
                "Mean_Delta_Global": sc_kg["Mean_Delta_Global"],
                "KG_Raw": sc_kg["CellGemma_Raw"],
                "KG_VehicleCal_vs_NTC": sc_kg["CellGemma_VehicleCal"],
                "NoKG_Raw": sc_no["CellGemma_Raw"],
                "NoKG_VehicleCal_vs_NTC": sc_no["CellGemma_VehicleCal"],
            })

    exp3b_summary = {
        "n_runs": len(comp_3b),
        "regime_means": regime_summary,
        "kg_vs_nokg_mean": pd.DataFrame(kg_vs_nokg_rows).mean().round(4).to_dict() if kg_vs_nokg_rows else {},
        "kg_vs_ntc_mean": pd.DataFrame(kg_vs_ntc_rows).mean().round(4).to_dict() if kg_vs_ntc_rows else {},
        "n_replogle_gt_targets_scored": len(k562_gt_scorecards),
        "replogle_gt_scorecards": k562_gt_scorecards,
    }
    atomic_write_json(ARTIFACTS_DIR / "exp3b_k562_summary.json", exp3b_summary, indent=2)
    print("[Exp3B K562 요약] KG vs NoKG:", exp3b_summary["kg_vs_nokg_mean"], "| KG vs NTC:", exp3b_summary["kg_vs_ntc_mean"])
    print(f"[PASS] NB3 전체 완료! Exp3A={len(comp_3a)}건, Exp3B={len(comp_3b)}건")
else:
    print(f"[대기] Exp 3B 현재 {len(comp_3b)}/{len(expected_3b_keys)}건 완료. 모든 샤드 완료 시 자동 병합됩니다.")
'''),
        _code_cell(_build_unassign_cell()),
    ]
    return _wrap_notebook(cells, pkg_hashes, gpu=True, gpu_type=gpu_type)


def build_nb4(pkg_sources: Dict[str, str], pkg_hashes: Dict[str, str]) -> Dict[str, Any]:
    """NB4: 종합 분석, 300 DPI 출판용 그림 생성, 24-파일 SHA-256 봉인, Fail-Closed 최종 검증 (CPU, 0 CU)."""
    cells = [
        _md_cell("""# AuditCell V2 - NB4: 종합 통계·출판용 그림(300 DPI)·24-파일 SHA-256 봉인 & Fail-Closed 검증

- **권장 런타임**: CPU (GPU 불필요, **0 CU**, 약 2-3분)
- **수행 작업**:
  1. NB0-NB3 전체 산출물 로드, Exp 2 약물 단위 순열·부트스트랩 추론, B2M 발화율·2048 상한 도달률 집계 및 통합(`auditcell_v2_verified_results.json`)
  2. 출판용 300 DPI PNG + 벡터 PDF 그림 4종 자동 생성
  3. 16개 핵심 아티팩트 + 8개 출판용 그림(총 24파일) `SHA256SUMS_V2.txt` 봉인
  4. `verify_v2_manifest` 및 `verify_v2_full_results(..., strict_complete=True)` Fail-Closed 최종 PASS 확인"""),
        _code_cell(_build_bootstrap_cell(pkg_sources, pkg_hashes)),
        _code_cell('''# ============================================================
# [NB4-1] 전체 실험 결과 집계 & 통합 verified_results JSON 생성
# ============================================================
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from auditcell_v2.checkpoint import (
    AtomicJSONLCheckpointer,
    atomic_write_json,
    merge_shards_into_main,
    write_sha256_manifest,
)
from auditcell_v2.config import (
    DEFAULT_MAX_NEW_TOKENS,
    MODEL_ID,
    PATHWAY_MODULES,
    PINNED_COMMIT_SHA,
    REPURPOSING_HYPOTHESIS_TESTS,
)
from auditcell_v2.decoder import (
    NumpyExpressionDecoder,
    load_safetensors_numpy,
    reconstruct_expression,
)
from auditcell_v2.metrics import compute_pathway_scores, residual_pearson_r
from auditcell_v2.prompts import load_control_cell
from auditcell_v2.smiles_audit import (
    analyze_bpe_drug_level,
    deduplicate_exp2_rows,
    summarize_exp2_aromatic_stratification,
)
from auditcell_v2.stats import (
    run_hypothesis_battery,
    run_stratified_paired_analysis,
    summarize_exp3a_clamp_sign_sensitivity,
)
from auditcell_v2.verifier import (
    REQUIRED_V2_ARTIFACTS,
    REQUIRED_V2_FIGURE_RELS,
    audit_bs1_determinism,
    compute_b2m_firing_by_cond,
    compute_token_cap_hit_rates,
    verify_v2_full_results,
    verify_v2_manifest,
)

# 샤드 파일이 남아 있으면 먼저 메인 JSONL로 안전 병합
for _jsonl_name in (
    "exp1_ground_truth_tahoe.jsonl",
    "exp2_smiles_audit.jsonl",
    "exp2_smiles_stochastic.jsonl",
    "exp3a_repurposing_n100.jsonl",
    "exp3b_k562_crispr.jsonl",
):
    _p = ARTIFACTS_DIR / _jsonl_name
    _sh_dir = ARTIFACTS_DIR / "shards"
    if _sh_dir.is_dir() and list(_sh_dir.glob(f"{_p.stem}.shard*.jsonl")):
        _n_m = merge_shards_into_main(_p)
        print(f"[MERGE] {_jsonl_name} 샤드 통합 완료 ({_n_m}건)")

manifest = json.loads((ARTIFACTS_DIR / "v2_experiment_manifest.json").read_text(encoding="utf-8"))
parity_doc = json.loads((ARTIFACTS_DIR / "parity_gate.json").read_text(encoding="utf-8"))
exp1_sc = json.loads((ARTIFACTS_DIR / "exp1_baseline_scorecard.json").read_text(encoding="utf-8"))
df_exp2 = pd.read_csv(ARTIFACTS_DIR / "exp2_smiles_summary.csv")
bpe_rc = json.loads((ARTIFACTS_DIR / "exp2_bpe_root_cause.json").read_text(encoding="utf-8"))

exp1_jsonl_path = ARTIFACTS_DIR / "exp1_ground_truth_tahoe.jsonl"
exp1_map = AtomicJSONLCheckpointer(exp1_jsonl_path).load_completed() if exp1_jsonl_path.is_file() else {}
exp2_jsonl_path = ARTIFACTS_DIR / "exp2_smiles_audit.jsonl"
exp2_map = AtomicJSONLCheckpointer(exp2_jsonl_path).load_completed() if exp2_jsonl_path.is_file() else {}
exp2_stoch_jsonl_path = ARTIFACTS_DIR / "exp2_smiles_stochastic.jsonl"
exp2_stoch_map = AtomicJSONLCheckpointer(exp2_stoch_jsonl_path).load_completed() if exp2_stoch_jsonl_path.is_file() else {}
exp3a_map = AtomicJSONLCheckpointer(ARTIFACTS_DIR / "exp3a_repurposing_n100.jsonl").load_completed()
repurp_all = list(exp3a_map.values())
repurp_greedy = [r for r in repurp_all if r.get("decode_mode", "greedy") == "greedy"]
repurp_stoch = [r for r in repurp_all if r.get("decode_mode") == "temp0.7"]
k562_all = list(AtomicJSONLCheckpointer(ARTIFACTS_DIR / "exp3b_k562_crispr.jsonl").load_completed().values())
quant_all_raw = list(AtomicJSONLCheckpointer(ARTIFACTS_DIR / "exp4_quantization_15drugs.jsonl").load_completed().values())
quant_all = [q for q in quant_all_raw if q.get("drug") != "DMSO"]

# Exp 2 약물 단위 추론(전체 300행 + 고유 278행 중복 제거 + 방향족 19종/비방향족 11종 층화)
exp2_records = df_exp2.to_dict(orient="records")
drug_level_inf = analyze_bpe_drug_level(
    exp2_records,
    distance_cols=("bpe_norm_lev", "bpe_multiset_jaccard", "char_norm_lev", "tok_len_delta_ratio"),
    target_cols=("collapse_1_minus_r_res", "sign_flip_pct"),
)
smiles_lookup = {
    (str(r["drug"]), int(r["cell_idx"]), str(r["variant"])): str(r["smiles"])
    for r in exp2_map.values()
    if "drug" in r and "cell_idx" in r and "variant" in r and "smiles" in r
}
if not smiles_lookup:
    for d_obj in manifest.get("drugs", []):
        for v_obj in d_obj.get("variants", []):
            smiles_lookup[(str(d_obj.get("drug", "")), str(v_obj.get("variant", "")))] = str(v_obj.get("smiles", ""))
exp2_unique_records = deduplicate_exp2_rows(exp2_records, smiles_map=smiles_lookup)
drug_level_inf_unique = analyze_bpe_drug_level(
    exp2_unique_records,
    distance_cols=("bpe_norm_lev", "bpe_multiset_jaccard", "char_norm_lev", "tok_len_delta_ratio"),
    target_cols=("collapse_1_minus_r_res", "sign_flip_pct"),
)
arom_drugs = [d["drug"] for d in manifest.get("drugs", []) if d.get("has_aromatic_bonds")]
nonarom_drugs = [d["drug"] for d in manifest.get("drugs", []) if not d.get("has_aromatic_bonds")]
aromatic_strat = summarize_exp2_aromatic_stratification(exp2_records, arom_drugs, nonarom_drugs)

bpe_rc["drug_level_inference"] = drug_level_inf
bpe_rc["drug_level_inference_unique"] = drug_level_inf_unique
bpe_rc["aromatic_stratification"] = aromatic_strat
atomic_write_json(ARTIFACTS_DIR / "exp2_bpe_root_cause.json", bpe_rc, indent=2)

exp2_stoch_path = ARTIFACTS_DIR / "exp2_stochastic_summary.json"
exp2_stoch_summary = json.loads(exp2_stoch_path.read_text(encoding="utf-8")) if exp2_stoch_path.is_file() else {}
exp3b_sum_path = ARTIFACTS_DIR / "exp3b_k562_summary.json"
exp3b_summary = json.loads(exp3b_sum_path.read_text(encoding="utf-8")) if exp3b_sum_path.is_file() else {}

exp3a_stats = run_hypothesis_battery(repurp_greedy, REPURPOSING_HYPOTHESIS_TESTS)
exp3a_strata = run_stratified_paired_analysis(
    repurp_greedy, "cell_line", "Simva_5.0", "Simva_0.5", "B2M", exclude_unknown=True
)
exp3a_stoch_stats = run_hypothesis_battery(repurp_stoch, REPURPOSING_HYPOTHESIS_TESTS) if len(repurp_stoch) >= 12 else []

# 동일 첫 10개 세포(C0-C9) 기준 greedy vs temp=0.7 매칭 비교
stoch_cells = sorted({int(r["cell_idx"]) for r in repurp_stoch if "cell_idx" in r})
repurp_greedy_matched = [r for r in repurp_greedy if int(r.get("cell_idx", -1)) in set(stoch_cells)]
exp3a_greedy_matched_n10_stats = (
    run_hypothesis_battery(repurp_greedy_matched, REPURPOSING_HYPOTHESIS_TESTS)
    if len(stoch_cells) >= 2 and len(repurp_greedy_matched) >= 12
    else []
)

# 정확한 B2M 발화율(B2M_Hit/parse_residual_genes), 전 6개 JSONL 2048 상한 도달률, bs=1 독립 중복 60쌍 결정성 집계
b2m_firing_by_cond = compute_b2m_firing_by_cond(repurp_greedy)
cap_hit_rates = compute_token_cap_hit_rates(ARTIFACTS_DIR, max_new_tokens=DEFAULT_MAX_NEW_TOKENS)
bs1_determinism = audit_bs1_determinism(exp1_map, exp2_map, manifest.get("drugs", []))

# 핀된 Tahoe Stage 2 디코더가 가용한 경우(주입/환경변수/로컬 HF 캐시/Colab HF) Exp 3A clamp_sign=True 민감도표 및 Gap 1 4종 디코더 교차검증 산출
exp3a_clamp_sensitivity = {}
decoder_crosscheck = {}
_dec_dir = globals().get("TAHOE_DECODER_DIR") or os.environ.get("AUDITCELL_TAHOE_DECODER_DIR")
_ctrl_path = globals().get("CONTROLS_PATH") or os.environ.get("AUDITCELL_CONTROLS_PATH")
if _dec_dir is None or _ctrl_path is None:
    _hf_snap = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{MODEL_ID.replace('/', '--')}" / "snapshots" / PINNED_COMMIT_SHA
    if _ctrl_path is None and (_hf_snap / "controls_sample.json").is_file():
        _ctrl_path = _hf_snap / "controls_sample.json"
    if _dec_dir is None and (_hf_snap / "decoders" / "tahoe" / "model.safetensors").is_file():
        _dec_dir = _hf_snap / "decoders" / "tahoe"
if (_dec_dir is None or _ctrl_path is None) and globals().get("IN_COLAB", False):
    try:
        from huggingface_hub import hf_hub_download
        _ctrl_path = Path(hf_hub_download(MODEL_ID, "controls_sample.json", revision=PINNED_COMMIT_SHA))
        _dec_cfg_p = Path(hf_hub_download(MODEL_ID, "decoders/tahoe/config.json", revision=PINNED_COMMIT_SHA))
        hf_hub_download(MODEL_ID, "decoders/tahoe/model.safetensors", revision=PINNED_COMMIT_SHA)
        hf_hub_download(MODEL_ID, "decoders/tahoe/mean_delta_global.json", revision=PINNED_COMMIT_SHA)
        _dec_dir = _dec_cfg_p.parent
    except Exception as _exc:
        print(f"[주의] Colab HF 디코더 자동 로드 생략: {_exc}")

if (
    _dec_dir is not None
    and _ctrl_path is not None
    and Path(_dec_dir).is_dir()
    and Path(_ctrl_path).is_file()
    and repurp_all
    and all("text" in _r for _r in repurp_all)
):
    _dec_dir_p = Path(_dec_dir)
    _dec_cfg = json.loads((_dec_dir_p / "config.json").read_text(encoding="utf-8"))
    _dec_np = NumpyExpressionDecoder(
        _dec_cfg["input_dim"], _dec_cfg["hidden_dims"], load_safetensors_numpy(_dec_dir_p / "model.safetensors")
    )
    _controls_all = json.loads(Path(_ctrl_path).read_text(encoding="utf-8"))
    _md_dict = json.loads((_dec_dir_p / "mean_delta_global.json").read_text(encoding="utf-8"))
    _max_cidx = max([int(r["cell_idx"]) for r in repurp_all if "cell_idx" in r] + [9])
    _cells_by_idx = {i: load_control_cell(_controls_all, "tahoe", i, _md_dict) for i in range(_max_cidx + 1)}
    exp3a_clamp_sensitivity = summarize_exp3a_clamp_sign_sensitivity(
        repurp_all, _cells_by_idx, _dec_np, int(_dec_cfg["input_dim"]), PATHWAY_MODULES, REPURPOSING_HYPOTHESIS_TESTS
    )
    # Gap 1 디코더 기반 교차검증 4종 수치 독립 재계산:
    # (1) Exp 1 310행 토큰/부호위반 정합성 & Exp 3A 660행 NumPy vs Colab PyTorch 저장 점수 최대 절대 오차
    _e1_mismatch = 0
    for _r1_row in exp1_map.values():
        _c1 = _cells_by_idx[int(_r1_row["cell_idx"])]
        _rec1 = reconstruct_expression(
            _r1_row["text"], _c1.genes, _c1.ctrl_expr, _c1.baseline, _dec_np, input_dim=_dec_cfg["input_dim"]
        )
        if (
            len(_rec1.up) != int(_r1_row.get("n_up", -1))
            or len(_rec1.down) != int(_r1_row.get("n_dn", -1))
            or _rec1.sign_violation_count != int(_r1_row.get("sign_violation_count", -1))
        ):
            _e1_mismatch += 1
    _e3a_max_abs_err = 0.0
    for _r3_row in repurp_all:
        _c3 = _cells_by_idx[int(_r3_row["cell_idx"])]
        _rec3 = reconstruct_expression(
            _r3_row["text"], _c3.genes, _c3.ctrl_expr, _c3.baseline, _dec_np, input_dim=_dec_cfg["input_dim"]
        )
        _sc3 = compute_pathway_scores(_rec3.pred_lfc, _c3.genes, PATHWAY_MODULES)
        for _sk, _sv in _sc3.items():
            if _sk in _r3_row and _r3_row[_sk] is not None:
                _e3a_max_abs_err = max(_e3a_max_abs_err, abs(float(_r3_row[_sk]) - float(_sv)))

    # (3) Exp 2 stochastic 90행 연속 잔차 상관 독립 재계산
    _exp2_stoch_recomp = {}
    if exp2_stoch_map:
        _c4 = _cells_by_idx[4]
        _st_cache = {
            _rk: reconstruct_expression(_r["text"], _c4.genes, _c4.ctrl_expr, _c4.baseline, _dec_np, input_dim=_dec_cfg["input_dim"])
            for _rk, _r in exp2_stoch_map.items()
        }
        _w_r, _k_r, _r1_r = [], [], []
        for _dobj in manifest.get("drugs", [])[:10]:
            _dn = _dobj["drug"]
            _orig = [_st_cache[f"EXP2_STOCH|{_dn}|Tahoe_Orig|C4|seed{s}"] for s in (1, 2, 3) if f"EXP2_STOCH|{_dn}|Tahoe_Orig|C4|seed{s}" in _st_cache]
            _kek = [_st_cache[f"EXP2_STOCH|{_dn}|PubChem_Kek|C4|seed{s}"] for s in (1, 2, 3) if f"EXP2_STOCH|{_dn}|PubChem_Kek|C4|seed{s}" in _st_cache]
            _rnd = [_st_cache[f"EXP2_STOCH|{_dn}|Rand1|C4|seed{s}"] for s in (1, 2, 3) if f"EXP2_STOCH|{_dn}|Rand1|C4|seed{s}" in _st_cache]
            for _i in range(len(_orig)):
                for _j in range(_i + 1, len(_orig)):
                    _w_r.append(residual_pearson_r(_orig[_i].res_lfc, _orig[_j].res_lfc))
            for _a, _b in zip(_orig, _kek):
                _k_r.append(residual_pearson_r(_a.res_lfc, _b.res_lfc))
            for _a, _b in zip(_orig, _rnd):
                _r1_r.append(residual_pearson_r(_a.res_lfc, _b.res_lfc))
        _exp2_stoch_recomp = {
            "n_runs": len(exp2_stoch_map),
            "within_tahoe_orig_3seed_mean_r_res": round(float(np.mean(_w_r)), 4) if _w_r else None,
            "cross_tahoe_vs_kek_mean_r_res": round(float(np.mean(_k_r)), 4) if _k_r else None,
            "cross_tahoe_vs_rand1_mean_r_res": round(float(np.mean(_r1_r)), 4) if _r1_r else None,
            "matches_saved_summary": (
                exp2_stoch_summary.get("within_tahoe_orig_3seed_mean_r_res") == (round(float(np.mean(_w_r)), 4) if _w_r else None)
                and exp2_stoch_summary.get("cross_tahoe_vs_kek_mean_r_res") == (round(float(np.mean(_k_r)), 4) if _k_r else None)
                and exp2_stoch_summary.get("cross_tahoe_vs_rand1_mean_r_res") == (round(float(np.mean(_r1_r)), 4) if _r1_r else None)
            ),
        }

    # (4) Exp 1 vs Exp 3A Celecoxib(C0-C9) 연속 잔차 r 및 바이트 일치 건수
    _cele_rs = []
    _cele_byte_matches = 0
    for _ci in range(10):
        _k1 = f"EXP1|Celecoxib|C{_ci}|bf16_greedy"
        _k3 = f"EXP3A|Cele_5.0|C{_ci}|greedy"
        if _k1 in exp1_map and _k3 in exp3a_map:
            if str(exp1_map[_k1].get("text", "")) == str(exp3a_map[_k3].get("text", "")):
                _cele_byte_matches += 1
            _c = _cells_by_idx[_ci]
            _r1 = reconstruct_expression(exp1_map[_k1]["text"], _c.genes, _c.ctrl_expr, _c.baseline, _dec_np, input_dim=_dec_cfg["input_dim"])
            _r3 = reconstruct_expression(exp3a_map[_k3]["text"], _c.genes, _c.ctrl_expr, _c.baseline, _dec_np, input_dim=_dec_cfg["input_dim"])
            _cele_rs.append(residual_pearson_r(_r1.res_lfc, _r3.res_lfc))

    decoder_crosscheck = {
        "reconstruction_parity_audit": {
            "exp1_n_rows_checked": len(exp1_map),
            "exp1_token_or_sv_mismatches": int(_e1_mismatch),
            "exp3a_n_rows_checked": len(repurp_all),
            "exp3a_score_max_abs_diff": float(f"{_e3a_max_abs_err:.2e}"),
        },
        "exp1_sign_violation_audit": exp1_sc.get("sign_violation_audit", {}),
        "exp2_stochastic_residual_r": _exp2_stoch_recomp if _exp2_stoch_recomp else exp2_stoch_summary,
        "exp1_vs_exp3a_celecoxib_c0_c9": {
            "n_cells": len(_cele_rs),
            "n_exact_byte_matches": int(_cele_byte_matches),
            "mean_r_res": round(float(np.mean(_cele_rs)), 4) if _cele_rs else None,
            "min_r_res": round(float(np.min(_cele_rs)), 4) if _cele_rs else None,
            "max_r_res": round(float(np.max(_cele_rs)), 4) if _cele_rs else None,
        },
    }

exp2_mean_cols = [c for c in ["r_res", "r_full", "jac100", "sign_flip_pct", "gt_top50_r", "gt_top50_r_vcal", "bpe_norm_lev"] if c in df_exp2.columns]

# Exp 4 보조 지표(GT 동률 및 2048-토큰 상한 도달 건수) 집계
q4_gt_ties = sum(
    1 for q in quant_all
    if q.get("gt_top50_r_bf16") is not None and q.get("gt_top50_r_4bit") is not None
    and abs(float(q["gt_top50_r_bf16"]) - float(q["gt_top50_r_4bit"])) < 1e-12
)
q4_cap_4bit = sum(1 for q in quant_all if int(q.get("n_gen_tokens_4bit", 0) or 0) >= DEFAULT_MAX_NEW_TOKENS)
q4_cap_bf16 = sum(
    1 for q in quant_all
    if f"EXP1|{q.get('drug')}|C4|bf16_greedy" in exp1_map
    and int(exp1_map[f"EXP1|{q.get('drug')}|C4|bf16_greedy"].get("n_gen_tokens", 0) or 0) >= DEFAULT_MAX_NEW_TOKENS
)

verified_results = {
    "version": "auditcell_v2.2",
    "model_id": MODEL_ID,
    "pinned_commit_sha": PINNED_COMMIT_SHA,
    "certified_batch_size": int(parity_doc["certified_batch_size"]),
    "bs1_determinism_audit": bs1_determinism,
    "n_drugs_audited": len(manifest["drugs"]),
    "n_repurposing_cells": len({r["cell_idx"] for r in repurp_greedy}),
    "exp1_reference_cell_line": exp1_sc.get("reference_cell_line", "ACH-000681 (A549)"),
    "exp1_win_vs_mean_delta": exp1_sc.get("win_vehiclecal_vs_mean_delta_top50_r", {}),
    "exp1_win_vs_raw": exp1_sc.get("win_vehiclecal_vs_raw_top50_r", {}),
    "exp1_win_raw_vs_mean_delta": exp1_sc.get("win_raw_vs_mean_delta_top50_r", {}),
    "exp1_win_raw_vs_mean_delta_clipped": exp1_sc.get("win_raw_vs_mean_delta_clipped_top50_r", {}),
    "exp1_win_residual_strict_vs_mean_delta": exp1_sc.get("win_residual_strict_vs_mean_delta_top50_r", {}),
    "exp1_sparsity_audit": exp1_sc.get("sparsity_audit", {}),
    "exp1_sign_violation_audit": exp1_sc.get("sign_violation_audit", {}),
    "exp1_clamp_sign_sensitivity": exp1_sc.get("clamp_sign_sensitivity", {}),
    "exp2_variant_means": df_exp2.groupby("variant")[exp2_mean_cols].mean().round(4).to_dict(orient="index"),
    "exp2_bpe_root_cause": bpe_rc,
    "exp2_drug_level_inference": drug_level_inf,
    "exp2_drug_level_inference_unique": drug_level_inf_unique,
    "exp2_aromatic_stratification": aromatic_strat,
    "exp2_stochastic_summary": exp2_stoch_summary,
    "exp3a_stats": exp3a_stats,
    "exp3a_b2m_strata": exp3a_strata,
    "exp3a_b2m_firing_by_cond": b2m_firing_by_cond,
    "exp3a_greedy_matched_n10_stats": exp3a_greedy_matched_n10_stats,
    "exp3a_stochastic_n10_stats": exp3a_stoch_stats,
    "exp3a_clamp_sign_sensitivity": exp3a_clamp_sensitivity,
    "token_cap_2048_hit_rates": cap_hit_rates,
    "decoder_crosscheck_audit": decoder_crosscheck,
    "exp3b_k562_n_runs": len(k562_all),
    "exp3b_k562_summary": exp3b_summary,
    "exp4_quantization_summary": {
        "n_drugs": len(quant_all),
        "cell_idx": 4,
        "mean_r_res": round(float(np.mean([q["r_res_bf16_vs_4bit"] for q in quant_all])), 4) if quant_all else None,
        "max_sign_flip_pct": round(float(np.max([q["sign_flip_pct"] for q in quant_all])), 3) if quant_all else None,
        "n_gt_top50_ties": int(q4_gt_ties),
        "n_cap_2048_4bit": int(q4_cap_4bit),
        "n_cap_2048_bf16": int(q4_cap_bf16),
    },
}
atomic_write_json(ARTIFACTS_DIR / "auditcell_v2_verified_results.json", verified_results, indent=2)
print("[OK] auditcell_v2_verified_results.json 생성 완료.")
'''),
        _code_cell(r'''# ============================================================
# [NB4-2] 출판용 300 DPI PNG + 벡터 PDF 그림 4종 생성 (최종 시각·통계 교정판)
# ============================================================
plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.3,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

rng_plot = np.random.default_rng(2026)

# ------------------------------------------------------------------
# Fig V2-1: A549 Top-50 |log2FC| 참조 비교 + Paired Delta (Matched-8 & n=30 분리)
# ------------------------------------------------------------------
per_drug_1 = exp1_sc.get("per_drug_pan_cell_line", [])
has_clipped = any("Mean_Delta_Global_Clipped" in d for d in per_drug_1)
base_specs = [
    ("Mean_Delta_Global", "MeanDelta\n(Unclipped)", "#4a5568", False),
]
if has_clipped:
    base_specs.append(("Mean_Delta_Global_Clipped", "MeanDelta\n(Clipped)", "#718096", False))
base_specs.extend([
    ("CellGemma_Raw", "CellGemma\nRaw", "#2b6cb0", False),
    ("CellGemma_Residual", "CellGemma\nResidual*", "#dd6b20", True),
    ("CellGemma_VehicleCal", "CellGemma\nVehicleCal*", "#c53030", True),
])

fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), gridspec_kw={"width_ratios": [1.28, 1.12]})
vals_strict = []
x_labels = []
for bkey, blab, _, use_strict in base_specs:
    cur_vals = []
    n_na = 0
    for d in per_drug_1:
        if bkey not in d:
            continue
        if use_strict and "top50_pearson_r_strict" in d[bkey]:
            v = d[bkey]["top50_pearson_r_strict"]
        else:
            v = d[bkey].get("top50_pearson_r")
        if v is None or not np.isfinite(float(v)):
            n_na += 1
        else:
            cur_vals.append(float(v))
    vals_strict.append(cur_vals if cur_vals else [0.0])
    x_labels.append(f"{blab}\n(n={len(cur_vals)}, NA={n_na})" if n_na > 0 else f"{blab}\n(n={len(cur_vals)})")

axes[0].boxplot(
    vals_strict,
    showmeans=True,
    meanprops={"marker": "^", "markerfacecolor": "#1a202c", "markeredgecolor": "#1a202c", "markersize": 5.5},
    medianprops={"color": "#d69e2e", "linewidth": 1.6},
    flierprops={"marker": "", "markersize": 0},
    widths=0.46,
)
for i, (vals, (_, _, col, _)) in enumerate(zip(vals_strict, base_specs), start=1):
    jit = rng_plot.normal(0.0, 0.06, size=len(vals))
    axes[0].scatter(np.full(len(vals), i) + jit, vals, color=col, alpha=0.65, s=22, zorder=3, edgecolors="white", linewidths=0.3)
div_x_a = (3.5 if has_clipped else 2.5)
axes[0].axvline(div_x_a, color="#a0aec0", linestyle=":", linewidth=1.1)
axes[0].axhline(0.0, color="#718096", linestyle="--", linewidth=0.9)
axes[0].set_xticks(range(1, len(base_specs) + 1))
axes[0].set_xticklabels(x_labels, fontsize=8.0)
axes[0].set_ylabel("Top-50 |log2FC| Pearson r (Tahoe A549 Ref.)")
axes[0].set_title("(a) A549 Top-50 Reference Correlation: Full (n=30) vs. Strict Non-Const (*)")
leg_a = [
    Line2D([0], [0], marker="^", color="w", markerfacecolor="#1a202c", markersize=6.5, label="Mean"),
    Line2D([0], [0], color="#d69e2e", linewidth=1.8, label="Median"),
]
axes[0].legend(handles=leg_a, loc="lower right", fontsize=7.8, frameon=True, ncol=2)

# Panel (b): Matched-8 Strict vs Full n=30 Paired Delta r 명확 분리 (봉인 10,000회 부트스트랩 CI 1:1 일치)
pair_specs = [
    ("Raw vs.\nMeanDelta\n(Unclipped)", "CellGemma_Raw", "Mean_Delta_Global", "top50_pearson_r", "#2b6cb0", False, "win_raw_vs_mean_delta_top50_r"),
]
if has_clipped:
    pair_specs.append(("Raw vs.\nMeanDelta\n(Clipped)", "CellGemma_Raw", "Mean_Delta_Global_Clipped", "top50_pearson_r", "#319795", False, "win_raw_vs_mean_delta_clipped_top50_r"))
pair_specs.append(("Residual/VCal vs.\nMeanDelta (Unclipped)\nStrict*", "CellGemma_Residual", "Mean_Delta_Global", "top50_pearson_r_strict", "#dd6b20", True, "win_residual_strict_vs_mean_delta_top50_r"))
pair_specs.append(("VehicleCal vs.\nMeanDelta (Unclipped)\n0-imputed†", "CellGemma_VehicleCal", "Mean_Delta_Global", "top50_pearson_r", "#c53030", True, "win_vehiclecal_vs_mean_delta_top50_r"))

delta_lists = []
pair_labels = []
all_diff_vals = []
for plab, ckey, rkey, mkey, pcol, show_n, sc_key in pair_specs:
    diffs = []
    for d in per_drug_1:
        if ckey in d and rkey in d:
            cv = d[ckey].get(mkey)
            if cv is None and mkey == "top50_pearson_r_strict" and "top50_pearson_r_strict" not in d[ckey]:
                cv = d[ckey].get("top50_pearson_r")
            rv = d[rkey].get(mkey)
            if rv is None and mkey == "top50_pearson_r_strict" and "top50_pearson_r_strict" not in d[rkey]:
                rv = d[rkey].get("top50_pearson_r")
            if cv is not None and rv is not None and np.isfinite(float(cv)) and np.isfinite(float(rv)):
                diffs.append(float(cv) - float(rv))
    delta_lists.append((diffs, pcol, sc_key))
    all_diff_vals.extend(diffs)
    wins = sum(1 for x in diffs if x > 1e-12)
    ties = sum(1 for x in diffs if abs(x) <= 1e-12)
    losses = len(diffs) - wins - ties
    n_suffix = f"n={len(diffs)}, " if show_n else ""
    pair_labels.append(f"{plab}\n({n_suffix}{wins}W/{ties}T/{losses}L)")

y_max_b = max(all_diff_vals) if all_diff_vals else 0.25
y_min_b = min(all_diff_vals) if all_diff_vals else -0.50
y_lbl_row = y_max_b + 0.055

axes[1].axhline(0.0, color="#718096", linestyle="--", linewidth=1.0)
div_x_b = (2.5 if has_clipped else 1.5)
axes[1].axvline(div_x_b, color="#a0aec0", linestyle=":", linewidth=1.1)
for idx, (diffs, pcol, sc_key) in enumerate(delta_lists, start=1):
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.size == 0:
        continue
    jit = rng_plot.normal(0.0, 0.06, size=arr.size)
    axes[1].scatter(np.full(arr.size, idx) + jit, arr, color=pcol, alpha=0.55, s=22, edgecolors="white", linewidths=0.3, zorder=2)
    sc_entry = exp1_sc.get(sc_key, {}) if isinstance(exp1_sc, dict) else {}
    if (
        isinstance(sc_entry, dict)
        and sc_entry.get("ci_low") is not None
        and sc_entry.get("ci_high") is not None
    ):
        mean_v = float(sc_entry.get("delta_mean", float(np.mean(arr))))
        lo = float(sc_entry["ci_low"])
        hi = float(sc_entry["ci_high"])
    else:
        mean_v = float(np.mean(arr))
        rng_ci1 = np.random.default_rng(2026)
        boots = rng_ci1.choice(arr, size=(10000, arr.size), replace=True).mean(axis=1)
        lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    axes[1].errorbar(idx, mean_v, yerr=[[max(0.0, mean_v - lo)], [max(0.0, hi - mean_v)]], fmt="D", color="#1a202c", ecolor="#1a202c", capsize=4, markersize=5.2, zorder=5)
    axes[1].text(
        idx, y_lbl_row, f"Δ={mean_v:+.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold",
        color="#1a202c", bbox={"facecolor": "#f7fafc", "edgecolor": "#cbd5e0", "boxstyle": "round,pad=0.22"}, zorder=6,
    )
axes[1].set_ylim(y_min_b - 0.06, y_lbl_row + 0.095)
axes[1].set_xticks(range(1, len(pair_labels) + 1))
axes[1].set_xticklabels(pair_labels, fontsize=7.8)
axes[1].set_ylabel("Paired Δ Pearson r (Candidate − Reference)")
axes[1].set_title("(b) Paired Drug-Level Δr (Mean ◆ ± 95% Boot. CI)")

sp_audit = exp1_sc.get("sparsity_audit", {})
n_tot_d = int(sp_audit.get("n_drugs_total", len(per_drug_1)))
n_val_d = int(sp_audit.get("n_drugs_residual_valid_top50", len(delta_lists[2][0]) if len(delta_lists) > 2 else 0))
n_con_d = int(sp_audit.get("n_drugs_residual_constant_zero_top50", max(0, n_tot_d - n_val_d)))
nz_slots = int(sp_audit.get("top50_decoded_nonzero_slots", 0))
tot_slots = int(sp_audit.get("top50_total_slots", 0))
cov_pct = sp_audit.get("top50_decoded_coverage_pct", 0.0)
cond_acc = sp_audit.get("top50_conditional_emitted_dir_acc_pct")
cond_str = f"{cond_acc:.1f}%" if cond_acc is not None else "N/A"
ct_pool = exp1_sc.get("clamp_sign_sensitivity", {}).get("clamp_true", {}).get("top50_pooled_conditional_dir_acc", {})
ct_note = ""
if isinstance(ct_pool, dict) and ct_pool.get("pct") is not None:
    ct_note = f" ({float(ct_pool['pct']):.1f}% [{int(ct_pool['correct_slots'])}/{int(ct_pool['decoded_nonzero_slots'])}] under clamp_sign=True)"
cap1_line2 = (
    f"Residual non-zero Top-50 coverage: {cov_pct:.2f}% ({nz_slots:,}/{tot_slots:,} slots); conditional emitted dir. acc.: {cond_str}{ct_note}."
    if tot_slots > 0
    else f"Conditional emitted dir. acc.: {cond_str}{ct_note}."
)
fig.text(
    0.5, -0.025,
    f"*Strict non-constant subset (n={n_val_d}; {n_con_d}/{n_tot_d} drugs emit 0 non-zero Top-50 residuals -> NA). †0-imputed rule assigns r=0.0 to constant vectors across n={n_tot_d}.\n"
    f"{cap1_line2}",
    ha="center", va="top", fontsize=7.8, color="#4a5568",
)
fig.tight_layout(pad=1.2)
fig.savefig(FIGURES_DIR / "fig_v2_1_ground_truth_baselines.png", dpi=300, bbox_inches="tight", pad_inches=0.14)
fig.savefig(FIGURES_DIR / "fig_v2_1_ground_truth_baselines.pdf", bbox_inches="tight", pad_inches=0.14)
plt.close(fig)

# ------------------------------------------------------------------
# Fig V2-2: 30-Drug SMILES Serialization & Drug-Level Edit-Distance Assoc.
# ------------------------------------------------------------------
sub_ne = df_exp2[df_exp2["exact_string_match"] < 0.5].copy()
if "variant_group" in sub_ne.columns:
    sub_ne = sub_ne[sub_ne["variant_group"] == "exact_isomer"].copy()

fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.8))
v_order = ["RDKit_Arom", "PubChem_Kek", "NoStereo", "Rand1", "Rand2", "Rand3"]
v_display = ["RDKit\nArom", "RDKit\nKekulé*", "NoStereo†\n(1/30 diff)", "Rand1", "Rand2", "Rand3"]
v_colors = ["#3182ce", "#dd6b20", "#805ad5", "#e53e3e", "#c53030", "#9b2c2c"]
means_v, err_lo, err_hi = [], [], []
for v in v_order:
    sub_v = df_exp2[df_exp2["variant"] == v]
    per_d = sub_v.groupby("drug")["r_res"].mean().values if not sub_v.empty else np.array([0.0])
    mv = float(np.mean(per_d))
    if per_d.size >= 2:
        bs = rng_plot.choice(per_d, size=(5000, per_d.size), replace=True).mean(axis=1)
        lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    else:
        lo, hi = mv, mv
    means_v.append(mv)
    err_lo.append(max(0.0, mv - lo))
    err_hi.append(max(0.0, hi - mv))

bars = axes[0].bar(range(len(v_order)), means_v, yerr=[err_lo, err_hi], capsize=3.5, color=v_colors, alpha=0.88, edgecolor="#1a202c", linewidth=0.6)
bars[2].set_hatch("///")
axes[0].axhline(1.0, color="#2b6cb0", linestyle="--", linewidth=1.0, label="Tahoe_Orig self-ref (r = 1.0)")
for i, mv in enumerate(means_v):
    axes[0].text(i, mv + err_hi[i] + 0.025, f"{mv:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
axes[0].set_xticks(range(len(v_order)))
axes[0].set_xticklabels(v_display)
axes[0].set_ylabel("Mean Residual Pearson r (vs. Tahoe_Orig)")
axes[0].set_title("(a) 30-Drug SMILES Serialization Fragility (95% Boot. CI)")
axes[0].set_ylim(0.0, 1.15)
axes[0].legend(loc="upper right", fontsize=8.0, frameon=True)
axes[0].text(
    0.02, 0.80,
    "*PubChem_Kek = RDKit Kekulé\n†NoStereo = RDKit_Arom on 29/30 drugs",
    transform=axes[0].transAxes, fontsize=7.6, color="#2d3748", va="top",
    bbox={"boxstyle": "round,pad=0.28", "facecolor": "#f7fafc", "edgecolor": "#cbd5e0"},
)

# Panel (b): Drug-level (n=30) scatter + background 300 rows + OLS linear fit 범례 명시
if not sub_ne.empty:
    axes[1].scatter(
        sub_ne["bpe_norm_lev"], sub_ne["collapse_1_minus_r_res"],
        alpha=0.18, s=16, color="#a0aec0", label=f"All rows (n={len(sub_ne)})", zorder=1
    )
    drug_agg = sub_ne.groupby("drug")[["bpe_norm_lev", "collapse_1_minus_r_res"]].mean().reset_index()
    axes[1].scatter(
        drug_agg["bpe_norm_lev"], drug_agg["collapse_1_minus_r_res"],
        alpha=0.9, s=42, color="#c53030", edgecolors="white", linewidths=0.5,
        label=f"Drug means (n={len(drug_agg)})", zorder=3
    )
    if len(drug_agg) >= 3 and float(np.std(drug_agg["bpe_norm_lev"])) > 1e-12:
        m_sl, b_ic = np.polyfit(drug_agg["bpe_norm_lev"], drug_agg["collapse_1_minus_r_res"], 1)
        xs_line = np.linspace(float(drug_agg["bpe_norm_lev"].min()), float(drug_agg["bpe_norm_lev"].max()), 50)
        axes[1].plot(xs_line, m_sl * xs_line + b_ic, color="#9b2c2c", linewidth=1.7, linestyle="-", label="OLS linear fit", zorder=2)

dl_bpe = drug_level_inf.get("bpe_norm_lev__vs__collapse_1_minus_r_res", {})
dl_jac = drug_level_inf.get("bpe_multiset_jaccard__vs__collapse_1_minus_r_res", {})
dl_chr = drug_level_inf.get("char_norm_lev__vs__collapse_1_minus_r_res", {})
dl_u_bpe = drug_level_inf_unique.get("bpe_norm_lev__vs__collapse_1_minus_r_res", {})
rho_bpe = dl_bpe.get("spearman_rho")
p_bpe = dl_bpe.get("perm_p_two_sided")
ci_lo_b = dl_bpe.get("boot_ci_low")
ci_hi_b = dl_bpe.get("boot_ci_high")
rho_chr = dl_chr.get("spearman_rho")
rho_jac = dl_jac.get("spearman_rho")
if rho_bpe is not None and np.isfinite(float(rho_bpe)):
    box_txt = (
        f"Drug-level (n={dl_bpe.get('n_drugs', 0)}):\n"
        f"BPE Lev ρ = {float(rho_bpe):.3f} (perm p={float(p_bpe):.4f})\n"
        f"95% Boot. CI [{float(ci_lo_b):.2f}, {float(ci_hi_b):.2f}]\n"
        f"BPE Jaccard ρ = {float(rho_jac):.3f} | Char Lev ρ = {float(rho_chr):.3f}"
    )
    axes[1].text(
        0.03, 0.96, box_txt, transform=axes[1].transAxes, va="top", fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#fff5f5", "edgecolor": "#feb2b2"},
    )
axes[1].set_xlabel("Normalized Gemma BPE Token Levenshtein Distance")
axes[1].set_ylabel("Output Discordance (1 − residual Pearson r)")
axes[1].set_title("(b) Edit-Distance Association (Drug-Level Primary)")
axes[1].legend(loc="lower right", fontsize=7.9, frameon=True)

# 방향족 19종 / 비방향족 11종 층화 및 고유 278행 중복 제거 주석
ar_info = aromatic_strat.get("aromatic", {})
na_info = aromatic_strat.get("non_aromatic", {})
ar_rd = ar_info.get("variant_means", {}).get("RDKit_Arom", {}).get("r_res")
ar_kk = ar_info.get("variant_means", {}).get("PubChem_Kek", {}).get("r_res")
na_rd = na_info.get("variant_means", {}).get("RDKit_Arom", {}).get("r_res")
u_rho = dl_u_bpe.get("spearman_rho")
u_p = dl_u_bpe.get("perm_p_two_sided")
u_rows = dl_u_bpe.get("n_rows")
u_drugs = dl_u_bpe.get("n_drugs", 30)
if ar_rd is not None and ar_kk is not None and na_rd is not None:
    strat_cap = (
        f"Stratified by aromaticity: Aromatic (n={ar_info.get('n_drugs', 19)}): RDKit_Arom r={float(ar_rd):.3f} vs. RDKit_Kekulé r={float(ar_kk):.3f}; "
        f"Non-aromatic (n={na_info.get('n_drugs', 11)}): RDKit_Arom = RDKit_Kekulé r={float(na_rd):.3f} (identical SMILES)."
    )
    if u_rho is not None and np.isfinite(float(u_rho)):
        strat_cap += f" Unique-row sensitivity ({u_rows} rows / {u_drugs} drugs): BPE Lev ρ={float(u_rho):.3f} (p={float(u_p):.4f})."
    fig.text(0.5, -0.025, strat_cap, ha="center", va="top", fontsize=7.7, color="#4a5568")

fig.tight_layout(pad=1.2)
fig.savefig(FIGURES_DIR / "fig_v2_2_smiles_30drugs_bpe_rootcause.png", dpi=300, bbox_inches="tight", pad_inches=0.14)
fig.savefig(FIGURES_DIR / "fig_v2_2_smiles_30drugs_bpe_rootcause.pdf", bbox_inches="tight", pad_inches=0.14)
plt.close(fig)

# ------------------------------------------------------------------
# Fig V2-3: Exp 3A Fixed-Prompt Model-Behavior Case Study (Paired Delta vs DMSO)
# ------------------------------------------------------------------
df_3a = pd.DataFrame(repurp_greedy)
dmso_map = df_3a[df_3a["cond"] == "DMSO_0.05"].set_index("cell_idx")
cmp_conds = [
    ("Simva_0.05", "Simva\n0.05 µM", "#63b3ed"),
    ("Simva_0.5", "Simva\n0.5 µM", "#3182ce"),
    ("Simva_5.0", "Simva\n5.0 µM", "#c53030"),
    ("Niclo_5.0", "Niclo\n5.0 µM", "#dd6b20"),
    ("Cele_5.0", "Cele\n5.0 µM", "#2f855a"),
]
fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.8))
for panel_i, (metric_col, ylabel_txt, title_txt) in enumerate([
    ("B2M", "Paired Δ B2M LFC (Condition − DMSO 0.05 µM)", f"(a) Predicted B2M Δ vs. DMSO (n={verified_results['n_repurposing_cells']})"),
    ("Lipid_Synth", "Paired Δ Lipid_Synth LFC (Condition − DMSO 0.05 µM)", f"(b) Predicted Lipid_Synth Δ vs. DMSO (n={verified_results['n_repurposing_cells']})"),
]):
    ax = axes[panel_i]
    ax.axhline(0.0, color="#718096", linestyle="--", linewidth=1.0)
    x_ticks_lbl = []
    for idx, (ctag, clab, ccol) in enumerate(cmp_conds, start=1):
        sub_c = df_3a[df_3a["cond"] == ctag].set_index("cell_idx")
        common_c = sorted(set(sub_c.index) & set(dmso_map.index))
        diffs = (sub_c.loc[common_c, metric_col].astype(float) - dmso_map.loc[common_c, metric_col].astype(float)).values
        jit = rng_plot.normal(0.0, 0.07, size=len(diffs))
        ax.scatter(np.full(len(diffs), idx) + jit, diffs, color=ccol, alpha=0.45, s=18, edgecolors="none", zorder=2)
        mv = float(np.mean(diffs))
        rng_ci3 = np.random.default_rng(2026)
        boots = rng_ci3.choice(diffs, size=(10000, len(diffs)), replace=True).mean(axis=1)
        lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
        ax.errorbar(idx, mv, yerr=[[max(0.0, mv - lo)], [max(0.0, hi - mv)]], fmt="D", color="#1a202c", ecolor="#1a202c", capsize=4, markersize=5.0, zorder=4)
        if panel_i == 0:
            fi = b2m_firing_by_cond.get(ctag, {})
            fire_str = f"{fi.get('n_fired', 0)}/{fi.get('n_total', len(diffs))}"
            x_ticks_lbl.append(f"{clab}\n[fire {fire_str}]")
        else:
            x_ticks_lbl.append(clab)
    ax.set_xticks(range(1, len(cmp_conds) + 1))
    ax.set_xticklabels(x_ticks_lbl)
    ax.set_ylabel(ylabel_txt)
    ax.set_title(title_txt)

# 점(세포) / 마름모+수직 오차막대(평균 ± 95% CI) 범례 추가 (Panel (a) 좌하단 빈 공간)
h_cell = Line2D([0], [0], marker="o", color="w", markerfacecolor="#4a5568", alpha=0.65, markersize=5.5, label="Individual cell")
h_err = axes[0].errorbar([], [], yerr=[], fmt="D", color="#1a202c", ecolor="#1a202c", capsize=3.5, markersize=5.0, label="Mean ± 95% Boot. CI")
axes[0].legend(handles=[h_cell, h_err], loc="lower left", fontsize=7.9, frameon=True)

_dmso_fi = b2m_firing_by_cond.get("DMSO_0.05", {})
_dmso_b2m_mean = float(dmso_map["B2M"].astype(float).mean()) if "B2M" in dmso_map.columns and len(dmso_map) else 0.0
_cap_cele = cap_hit_rates.get("exp3a_greedy_Cele_5.0", {})
_cap_s5 = cap_hit_rates.get("exp3a_greedy_Simva_5.0", {})
_cap_dmso = cap_hit_rates.get("exp3a_greedy_DMSO_0.05", {})
_cap3_str = ""
if _cap_cele and _cap_s5 and _cap_dmso:
    _cap3_str = (
        f" | 2048-token cap hits: Cele {_cap_cele.get('n_cap', 0)}/{_cap_cele.get('n_total', 100)}, "
        f"Simva 5.0 {_cap_s5.get('n_cap', 0)}/{_cap_s5.get('n_total', 100)}, "
        f"DMSO {_cap_dmso.get('n_cap', 0)}/{_cap_dmso.get('n_total', 100)}."
    )
_cap3_lines = [
    f"Fixed-prompt model-behavior case study (no cell-line metadata; DMSO B2M token fired "
    f"{_dmso_fi.get('n_fired', 0)}/{_dmso_fi.get('n_total', len(dmso_map))} -> mean {_dmso_b2m_mean:+.4f}){_cap3_str}"
]
_cs3_n100 = exp3a_clamp_sensitivity.get("n100_greedy", {}) if isinstance(exp3a_clamp_sensitivity, dict) else {}
_cf3_list = _cs3_n100.get("clamp_false_stats", [])
_ct3_list = _cs3_n100.get("clamp_true_stats", [])
_s5_f = next((x for x in _cf3_list if x.get("cond_a") == "Simva_5.0" and x.get("cond_b") == "DMSO_0.05" and x.get("metric") == "B2M"), None)
_s5_t = next((x for x in _ct3_list if x.get("cond_a") == "Simva_5.0" and x.get("cond_b") == "DMSO_0.05" and x.get("metric") == "B2M"), None)
_n5_f = next((x for x in _cf3_list if x.get("cond_a") == "Niclo_5.0" and x.get("cond_b") == "DMSO_0.05" and x.get("metric") == "B2M"), None)
_n5_t = next((x for x in _ct3_list if x.get("cond_a") == "Niclo_5.0" and x.get("cond_b") == "DMSO_0.05" and x.get("metric") == "B2M"), None)
if _s5_f and _s5_t and _n5_f and _n5_t:
    _cap3_lines.append(
        f"Stage 2 sign-inversion audit: Simva 5.0 µM {_s5_f['n_pos']}↑ and Niclo 5.0 µM {_n5_f['n_pos']}↑ are Stage 2 −B2M sign-inversion artifacts "
        f"(clamp_sign=True -> Simva {_s5_t['n_pos']}↑ [{_s5_t['n_neg']}↓/{_s5_t['n_zero']} zero]; "
        f"Niclo {_n5_t['n_pos']}↑ [{_n5_t['n_neg']}↓/{_n5_t['n_zero']} zero]; "
        f"Niclo vs. DMSO, clamp on/off: p={float(_n5_t['wilcoxon_p']):.2e} vs. {float(_n5_f['wilcoxon_p']):.2e})."
    )
fig.text(
    0.5, -0.025,
    "\n".join(_cap3_lines),
    ha="center", va="top", fontsize=7.7, color="#4a5568",
)
fig.tight_layout(pad=1.2)
fig.savefig(FIGURES_DIR / "fig_v2_3_repurposing_n100_stratified.png", dpi=300, bbox_inches="tight", pad_inches=0.14)
fig.savefig(FIGURES_DIR / "fig_v2_3_repurposing_n100_stratified.pdf", bbox_inches="tight", pad_inches=0.14)
plt.close(fig)

# ------------------------------------------------------------------
# Fig V2-4: K562 Prompt Sensitivity (Split NTC/FakeGene) + C4 4-bit NF4
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.9))
k_r = exp3b_summary.get("kg_vs_nokg_mean", {}).get("r_res")
if k562_all:
    df_k562 = pd.DataFrame(k562_all)
    if "cond" in df_k562.columns:
        def _k562_bucket(row):
            cg = str(row.get("cond_group", ""))
            if cg != "Null":
                return cg
            c_txt = str(row.get("cond", "")).upper()
            if "NTC" in c_txt:
                return "Null: NTC"
            if "FAKE" in c_txt:
                return "Null: FakeGene"
            return "Null"
        df_k562["plot_grp"] = df_k562.apply(_k562_bucket, axis=1)
    else:
        df_k562["plot_grp"] = df_k562["cond_group"].astype(str)

    grp_candidates = ["KG", "NoKG", "Null: NTC", "Null: FakeGene", "Null"]
    grp_order = [g for g in grp_candidates if g in set(df_k562["plot_grp"])]
    grp_colors = {"KG": "#2b6cb0", "NoKG": "#319795", "Null: NTC": "#dd6b20", "Null: FakeGene": "#c53030", "Null": "#c53030"}
    if grp_order:
        l2_groups = [df_k562[df_k562["plot_grp"] == g]["l2_vs_md"].astype(float).values for g in grp_order]
        axes[0].boxplot(
            l2_groups, showmeans=True,
            meanprops={"marker": "^", "markerfacecolor": "#1a202c", "markeredgecolor": "#1a202c", "markersize": 5.0},
            medianprops={"color": "#d69e2e", "linewidth": 1.5},
            flierprops={"marker": "", "markersize": 0},
            widths=0.5,
        )
        for idx, (g, vals) in enumerate(zip(grp_order, l2_groups), start=1):
            jit = rng_plot.normal(0.0, 0.07, size=len(vals))
            axes[0].scatter(np.full(len(vals), idx) + jit, vals, color=grp_colors.get(g, "#4a5568"), alpha=0.45, s=16, edgecolors="none", zorder=2)
        axes[0].set_xticks(range(1, len(grp_order) + 1))
        axes[0].set_xticklabels([f"{g}\n(n={len(v)})" for g, v in zip(grp_order, l2_groups)])
        axes[0].axhline(1.0, color="#718096", linestyle="--", linewidth=0.9)
        axes[0].set_ylabel("L2 Norm Ratio vs. mean_delta_global")
        axes[0].set_title("(a) K562 CRISPR Prompt Sensitivity (No Replogle GT)")
        leg_4a = [
            Line2D([0], [0], marker="^", color="w", markerfacecolor="#1a202c", markersize=6.0, label="Mean"),
            Line2D([0], [0], color="#d69e2e", linewidth=1.6, label="Median"),
        ]
        axes[0].legend(handles=leg_4a, loc="lower right", fontsize=7.8, frameon=True)

if quant_all:
    df_q4 = pd.DataFrame(quant_all).sort_values("r_res_bf16_vs_4bit", ascending=True)
    y_pos = np.arange(len(df_q4))
    r_vals_q = df_q4["r_res_bf16_vs_4bit"].astype(float).values
    flips_q = df_q4["sign_flip_pct"].astype(float).values
    bar_cols = ["#c53030" if fl > 0.0 else "#2b6cb0" for fl in flips_q]
    axes[1].barh(y_pos, r_vals_q, color=bar_cols, alpha=0.88)
    mean_q = float(np.mean(r_vals_q))
    axes[1].axvline(mean_q, color="#1a202c", linestyle="--", linewidth=1.1, zorder=2)
    for yp, rv, fl in zip(y_pos, r_vals_q, flips_q):
        lbl = f"{rv:.3f} (flip {fl:.2f}%)" if fl > 0.0 else f"{rv:.3f}"
        axes[1].text(
            rv + 0.012, yp, lbl, va="center", ha="left", fontsize=7.5,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.9, "alpha": 1.0}, zorder=6,
        )
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(df_q4["drug"].values, fontsize=8.0)
    axes[1].set_xlim(0.0, 1.28)
    axes[1].set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axes[1].set_xlabel("Residual Pearson r (bf16 vs. 4-bit NF4)")
    axes[1].set_title(f"(b) 4-bit NF4 Fidelity ({len(df_q4)} Compounds, Single C4 Input)")
    leg_4b = [
        Patch(facecolor="#2b6cb0", alpha=0.88, label="Sign flip = 0%"),
        Patch(facecolor="#c53030", alpha=0.88, label="Sign flip > 0%"),
        Line2D([0], [0], color="#1a202c", linestyle="--", linewidth=1.1, label=f"Mean r = {mean_q:.3f}"),
    ]
    axes[1].legend(handles=leg_4b, loc="lower right", fontsize=7.6, frameon=True)

cap4_lines = []
if k_r is not None:
    _n_k562_tgts = len(manifest.get("k562_targets", []))
    _n_k562_cells = (
        len({int(r["cell_idx"]) for r in k562_all if "cell_idx" in r})
        if k562_all and any("cell_idx" in r for r in k562_all)
        else 10
    )
    _cap_k562 = cap_hit_rates.get("exp3b_k562", {})
    _k562_cap_str = (
        f"; K562 2048-token cap hits: {_cap_k562.get('n_cap', 0)}/{_cap_k562.get('n_total', len(k562_all))} ({float(_cap_k562.get('pct', 0.0)):.1f}%)"
        if _cap_k562
        else ""
    )
    cap4_lines.append(
        f"(a) KG vs. NoKG mean residual r = {float(k_r):.3f} ({_n_k562_tgts} targets × {_n_k562_cells} cells){_k562_cap_str}."
    )
if quant_all:
    qsum = verified_results["exp4_quantization_summary"]
    cap4_lines.append(
        f"(b) A549 Top-50 GT r ties: {qsum['n_gt_top50_ties']}/{qsum['n_drugs']}; "
        f"2048-token cap hits: {qsum['n_cap_2048_4bit']}/{qsum['n_drugs']} (4-bit) & {qsum['n_cap_2048_bf16']}/{qsum['n_drugs']} (bf16); "
        f"sign-flip % denominator = genes emitted in both outputs."
    )
if cap4_lines:
    fig.text(0.5, -0.025, "\n".join(cap4_lines), ha="center", va="top", fontsize=7.7, color="#4a5568")

fig.tight_layout(pad=1.2)
fig.savefig(FIGURES_DIR / "fig_v2_4_crispr_and_quantization.png", dpi=300, bbox_inches="tight", pad_inches=0.14)
fig.savefig(FIGURES_DIR / "fig_v2_4_crispr_and_quantization.pdf", bbox_inches="tight", pad_inches=0.14)
plt.close(fig)

print("[OK] 출판용 300 DPI PNG + 벡터 PDF 그림 4종 생성 완료:", sorted(p.name for p in FIGURES_DIR.glob("fig_v2_*")))
'''),
        _code_cell('''# ============================================================
# [NB4-3] 24-파일 SHA256SUMS_V2.txt 봉인 및 Fail-Closed 최종 전수 검증
# ============================================================
lock_candidates = list(REQUIRED_V2_ARTIFACTS) + list(REQUIRED_V2_FIGURE_RELS)
present_files = [f for f in lock_candidates if (ARTIFACTS_DIR / f).is_file()]
hashes = write_sha256_manifest(ARTIFACTS_DIR, present_files, ARTIFACTS_DIR / "SHA256SUMS_V2.txt")
print(f"[OK] SHA256SUMS_V2.txt 생성 완료 ({len(hashes)}개 핵심 아티팩트+그림 봉인).")

# 완전 봉인 기본값 강제(n>=100, strict_complete=True); 합성 단위 테스트에서만 명시 플래그로 제어 가능
MIN_REPURPOSING_CELLS = int(globals().get("OVERRIDE_MIN_REPURPOSING_CELLS", 100))
STRICT_COMPLETE = bool(globals().get("OVERRIDE_STRICT_COMPLETE", True))
man_ok, man_errs = verify_v2_manifest(ARTIFACTS_DIR / "v2_experiment_manifest.json")
full_ok, full_errs = verify_v2_full_results(
    ARTIFACTS_DIR, min_repurposing_cells=MIN_REPURPOSING_CELLS, strict_complete=STRICT_COMPLETE
)
assert man_ok, f"매니페스트 검증 실패: {man_errs}"
assert full_ok, f"전체 결과 Fail-Closed 검증 실패: {full_errs}"
print("\\n=================================================================")
print(f"[PASS] AuditCell V2 전체 파이프라인 Fail-Closed 최종 검증 완료! ({len(hashes)} files locked, min_cells={MIN_REPURPOSING_CELLS}, strict={STRICT_COMPLETE})")
print("=================================================================")
'''),
    ]
    return _wrap_notebook(cells, pkg_hashes, gpu=False)


def _wrap_notebook(
    cells: List[Dict[str, Any]],
    pkg_hashes: Dict[str, str],
    gpu: bool,
    gpu_type: str = "A100",
) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.11.0",
        },
        "auditcell_v2_module_hashes": pkg_hashes,
    }
    if gpu:
        meta["colab"] = {"provenance": [], "gpuType": gpu_type}
        meta["accelerator"] = "GPU"
    else:
        meta["colab"] = {"provenance": []}

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": meta,
        "cells": cells,
    }


def main() -> int:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    shards_nb_dir = NB_DIR / "shards"
    shards_nb_dir.mkdir(parents=True, exist_ok=True)
    pkg_sources, pkg_hashes = _collect_pkg_sources()
    builders = {
        "v2_nb0_build_manifest_and_ground_truth.ipynb": build_nb0,
        "v2_nb1_parity_gate_and_smiles_audit.ipynb": build_nb1,
        "v2_nb2_ground_truth_and_quantization_benchmark.ipynb": build_nb2,
        "v2_nb3_n100_repurposing_and_k562_crispr.ipynb": build_nb3,
        "v2_nb4_analysis_figures_and_verify.ipynb": build_nb4,
    }
    for fname, fn in builders.items():
        nb = fn(pkg_sources, pkg_hashes)
        out_path = NB_DIR / fname
        out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"[GEN] {out_path.name} ({len(nb['cells'])} cells)")

    # L4 4분할 병렬 실행용 NB1 전용 런처 4개 생성
    for s_idx in range(4):
        nb_sh = build_nb1(pkg_sources, pkg_hashes, shard_idx=s_idx, num_shards=4, gpu_type="L4")
        sh_path = shards_nb_dir / f"v2_nb1_shard{s_idx}_of_4.ipynb"
        sh_path.write_text(json.dumps(nb_sh, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"[GEN] shards/{sh_path.name} ({len(nb_sh['cells'])} cells)")

    # NB3 4분할 병렬 실행용 런처 4개 생성 (기본 A100 요청, L4/G4/H100 등 20GB+ GPU 혼합 실행 가능)
    for s_idx in range(4):
        nb3_sh = build_nb3(pkg_sources, pkg_hashes, shard_idx=s_idx, num_shards=4, gpu_type="A100")
        sh3_path = shards_nb_dir / f"v2_nb3_shard{s_idx}_of_4.ipynb"
        sh3_path.write_text(json.dumps(nb3_sh, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"[GEN] shards/{sh3_path.name} ({len(nb3_sh['cells'])} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
