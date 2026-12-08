"""CellGemma 공식 프롬프트 조립, 셀 로더, 잔차 유전자 파서 모듈."""

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np

from .config import CELLGEMMA_PREAMBLE, DEFAULT_TOP_K_GENES


@dataclass(frozen=True)
class ControlCellRecord:
    """단일 대조군 세포의 발현 벡터 및 메타데이터 구조체."""

    dataset: str
    cell_idx: int
    cell_id: str
    cell_line: str
    genes: List[str]
    ctrl_expr: np.ndarray
    mean_vec: np.ndarray
    baseline: np.ndarray
    metadata: Dict[str, Any]


def extract_cell_line_label(cell_dict: Mapping[str, Any]) -> str:
    """controls_sample.json 세포 메타데이터에서 세포주 식별자를 안전하게 추출합니다."""
    candidate_keys = (
        "Cell_ID_DepMap",
        "cell_line_id",
        "cell_line",
        "cell_name",
        "depmap_id",
        "cvcl_id",
        "cell_type",
    )
    for key in candidate_keys:
        val = cell_dict.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return "UNKNOWN"


def load_control_cell(
    controls_all: Mapping[str, Any],
    dataset_name: str,
    cell_idx: int,
    mean_delta_dict: Mapping[str, float],
) -> ControlCellRecord:
    """controls_sample.json과 mean_delta_global에서 단일 대조군 세포 레코드를 로드합니다."""
    if dataset_name not in controls_all:
        raise KeyError(f"데이터셋 '{dataset_name}'을 controls_sample에서 찾을 수 없습니다.")
    ds = controls_all[dataset_name]
    cells = ds.get("cells", [])
    if cell_idx < 0 or cell_idx >= len(cells):
        raise IndexError(f"cell_idx={cell_idx}가 범위 [0, {len(cells) - 1}]를 벗어났습니다.")

    genes = [str(g).upper() for g in ds["genes"]]
    cell = cells[cell_idx]
    ctrl_expr = np.asarray(cell["expression"], dtype=np.float32)
    if ctrl_expr.shape != (len(genes),):
        raise ValueError(
            f"발현 벡터 길이({ctrl_expr.shape})와 유전자 수({len(genes)})가 불일치합니다."
        )

    md_up = {str(k).upper(): float(v) for k, v in mean_delta_dict.items()}
    mean_vec = np.asarray([md_up.get(g, 0.0) for g in genes], dtype=np.float32)
    baseline = np.maximum(0.0, ctrl_expr + mean_vec).astype(np.float32)

    meta = {k: v for k, v in cell.items() if k != "expression"}
    cell_id = str(cell.get("cell_id", f"{dataset_name}_C{cell_idx}"))
    cell_line = extract_cell_line_label(cell)
    return ControlCellRecord(
        dataset=dataset_name,
        cell_idx=cell_idx,
        cell_id=cell_id,
        cell_line=cell_line,
        genes=genes,
        ctrl_expr=ctrl_expr,
        mean_vec=mean_vec,
        baseline=baseline,
        metadata=meta,
    )


def top_genes_sentence(
    expr_vec: np.ndarray,
    genes: Sequence[str],
    k: int = DEFAULT_TOP_K_GENES,
) -> str:
    """발현량이 0보다 큰 상위 k개 유전자를 내림차순 공백 구분 문자열로 반환합니다.

    CellGemma 공식 구현과 동일하게 동률 처리 시 argsort 안정성 차이를 줄이면서도
    V1과 호환되도록 `np.argsort(v)[::-1]` 순서를 따릅니다.
    """
    if k <= 0 or len(genes) == 0:
        return ""
    v = np.asarray(expr_vec, dtype=np.float32)
    if v.shape != (len(genes),):
        raise ValueError("expr_vec 길이와 genes 길이가 일치해야 합니다.")
    ranked = [genes[i] for i in np.argsort(v)[::-1] if v[i] > 0.0]
    return " ".join(ranked[:k])


def build_drug_perturbation_text(
    drug_name: str,
    smiles: str,
    concentration: str,
) -> str:
    """Tahoe 소분자 교란 프롬프트 헤더를 생성합니다."""
    return (
        f"Drug name: {drug_name}\n"
        f"Drug SMILES: {smiles}\n"
        f"Concentration: {concentration}"
    )


def build_crispr_perturbation_text(target_text: str) -> str:
    """K562 CRISPR 교란 프롬프트 헤더를 생성합니다."""
    return f"Gene knockdown: {target_text.strip()}"


def build_cellgemma_prompt(
    perturbation_text: str,
    genes: Sequence[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    top_k: int = DEFAULT_TOP_K_GENES,
    preamble: str = CELLGEMMA_PREAMBLE,
) -> str:
    """CellGemma 공식 잔차 예측 프롬프트 본문을 조립합니다."""
    src_str = top_genes_sentence(ctrl_expr, genes, k=top_k)
    mean_str = top_genes_sentence(baseline, genes, k=top_k)
    return (
        f"{preamble}\n\n{perturbation_text}\n\n"
        f"Source: {src_str}\n\n"
        f"Mean Global prediction: {mean_str}\n"
        "Target: "
    )


def wrap_gemma_chat_turn(prompt: str) -> str:
    """Gemma 4 공식 단일 턴 프롬프트 래퍼를 적용합니다."""
    return f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"


def parse_residual_genes(
    text: str,
    gene_to_idx: Mapping[str, int],
) -> Tuple[List[str], List[str]]:
    """모델 출력 문자열에서 중복 없이 유효한 +상승/-하락 잔차 유전자 목록을 추출합니다.

    유효성 규칙(V1과 100% 동일):
    - 공백 분할 토큰 중 `+` 또는 `-`로 시작하는 토큰만 인정
    - 대문자 정규화 후 `gene_to_idx`에 존재하고 이전에 등장하지 않은 첫 출현만 채택
    """
    if not text:
        return [], []
    up: List[str] = []
    down: List[str] = []
    seen = set()
    for raw_tok in text.split():
        if len(raw_tok) < 2:
            continue
        prefix = raw_tok[0]
        if prefix == "+":
            g = raw_tok[1:].upper()
            if g in gene_to_idx and g not in seen:
                up.append(g)
                seen.add(g)
        elif prefix == "-":
            g = raw_tok[1:].upper()
            if g in gene_to_idx and g not in seen:
                down.append(g)
                seen.add(g)
    return up, down
