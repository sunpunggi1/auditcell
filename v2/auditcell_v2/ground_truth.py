"""Tahoe-100M 및 Replogle K562 습식(Wet-lab) 정답 정렬 및 5대 단순 기준선 스코어카드 모듈."""

from collections import Counter
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np
from scipy.stats import wilcoxon

from .metrics import (
    cosine_sim,
    direction_accuracy_pct,
    emitted_direction_metrics,
    pearson_r,
    pearson_r_or_none,
    spearman_rho,
    top_k_signed_jaccard_from_vectors,
    zscore_rmse,
)

# Tahoe-100M 및 Replogle parquet 컬럼 별칭 표준화 테이블
COLUMN_ALIASES: Dict[str, Tuple[str, ...]] = {
    "gene_name": ("gene_name", "gene", "gene_symbol", "symbol", "target_gene_name"),
    "log2FoldChange": ("log2FoldChange", "log2fc", "log2_fc", "lfc", "logfc", "delta"),
    "padj": ("padj", "p_adj", "fdr", "qval", "adj_p_val", "bh_fdr"),
    "drug": ("drug", "drug_name", "compound", "perturbation", "pert_name"),
    "cell_line": ("Cell_ID_DepMap", "cell_line_id", "cell_line", "cell_name", "depmap_id"),
    "baseMean": ("baseMean", "base_mean", "mean_expr"),
}


def resolve_column_map(columns: Sequence[str], required: Sequence[str] = ("gene_name", "log2FoldChange")) -> Dict[str, str]:
    """실제 데이터프레임 컬럼 목록에서 표준 키 -> 실제 컬럼명 매핑을 찾습니다."""
    col_lower = {str(c).lower(): str(c) for c in columns}
    resolved: Dict[str, str] = {}
    for std_name, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in columns:
                resolved[std_name] = alias
                break
            if alias.lower() in col_lower:
                resolved[std_name] = col_lower[alias.lower()]
                break
    missing = [req for req in required if req not in resolved]
    if missing:
        raise KeyError(
            f"필수 습식 정답 컬럼을 찾을 수 없습니다: {missing} (현재 컬럼: {list(columns)})"
        )
    return resolved


def normalize_concentration_str(val: Any) -> Optional[str]:
    """다양한 농도 표기(숫자, '5uM', '5.0 uM', '500 nM', '0.05 µM')를 CellGemma 표준 'X.Y uM' 형식으로 정규화합니다."""
    if val is None:
        return None
    if isinstance(val, (int, float, np.integer, np.floating)):
        fval = float(val)
        if not np.isfinite(fval):
            return None
        num_um = fval
    else:
        raw = str(val).strip()
        if not raw or raw.lower() in ("nan", "none", "null"):
            return None
        m = re.match(r"^\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*([a-zA-Zµμ]*)\s*$", raw)
        if not m:
            return raw if "um" in raw.lower() else f"{raw} uM"
        num = float(m.group(1))
        unit = m.group(2).lower().replace("µ", "u").replace("μ", "u")
        if unit == "nm":
            num_um = num / 1000.0
        elif unit == "mm":
            num_um = num * 1000.0
        elif unit in ("", "um"):
            num_um = num
        else:
            return raw
    s = f"{num_um:.6f}".rstrip("0")
    if s.endswith("."):
        s += "0"
    return f"{s} uM"


def select_drug_concentration(
    available_concs: Sequence[Any],
    preferred_conc: Optional[str] = None,
    fallback: str = "5.0 uM",
) -> Tuple[str, bool]:
    """습식 정답의 농도 목록에서 우선 농도 일치 또는 결정론적 최빈·최고 농도를 선정합니다.

    반환값: `(정규화된 농도 문자열, 습식 정답 내 실측 농도 매칭 여부)`
    """
    norm_list = [c for c in (normalize_concentration_str(v) for v in available_concs) if c is not None]
    if not norm_list:
        return normalize_concentration_str(preferred_conc) or fallback, False

    pref_norm = normalize_concentration_str(preferred_conc) if preferred_conc is not None else None
    counts = Counter(norm_list)
    if pref_norm is not None and pref_norm in counts:
        return pref_norm, True

    def _conc_sort_key(item: Tuple[str, int]) -> Tuple[int, float, str]:
        c_str, cnt = item
        try:
            num = float(c_str.split()[0])
        except Exception:
            num = -1.0
        return (cnt, num, c_str)

    best_conc = max(counts.items(), key=_conc_sort_key)[0]
    return best_conc, True


def build_cell_line_alias_map(
    cell_meta_rows: Sequence[Mapping[str, Any]],
    target_key_candidates: Sequence[str] = ("Cell_ID_DepMap", "cell_line_id", "cell_line", "depmap_id"),
    alias_key_candidates: Sequence[str] = (
        "Cell_ID_DepMap",
        "Cell_ID_Cellosaur",
        "cell_line_id",
        "cell_line",
        "cell_name",
        "depmap_id",
        "cvcl_id",
        "Cell_Name_Tahoe",
    ),
) -> Dict[str, str]:
    """Tahoe cell_line_metadata에서 다양한 세포주 표기(A549, CVCL 등)를 표준 DepMap ID로 매핑합니다."""
    alias_map: Dict[str, str] = {}
    for row in cell_meta_rows:
        canonical = None
        for tk in target_key_candidates:
            v = row.get(tk)
            if v is not None and str(v).strip() and str(v).strip().lower() != "nan":
                canonical = str(v).strip()
                break
        if canonical is None:
            continue
        alias_map[canonical.upper()] = canonical
        for ak in alias_key_candidates:
            v = row.get(ak)
            if v is not None and str(v).strip() and str(v).strip().lower() != "nan":
                alias_map[str(v).strip().upper()] = canonical
    return alias_map


def resolve_cell_line_gt_entry(
    cell_line: str,
    cl_gt_map: Mapping[str, Any],
    alias_map: Optional[Mapping[str, str]] = None,
) -> Tuple[Optional[str], Optional[Any]]:
    """세포주 라벨을 직접 일치 -> 대소문자 무시 -> alias_map 순으로 습식 정답 세포주 키에 매핑합니다."""
    if not cell_line or not cl_gt_map:
        return None, None
    key_raw = str(cell_line).strip()
    if key_raw in cl_gt_map:
        return key_raw, cl_gt_map[key_raw]

    cl_upper_to_orig = {str(k).strip().upper(): str(k) for k in cl_gt_map.keys()}
    key_up = key_raw.upper()
    if key_up in cl_upper_to_orig:
        orig_k = cl_upper_to_orig[key_up]
        return orig_k, cl_gt_map[orig_k]

    if alias_map:
        mapped = alias_map.get(key_up)
        if mapped:
            if mapped in cl_gt_map:
                return mapped, cl_gt_map[mapped]
            if mapped.upper() in cl_upper_to_orig:
                orig_k = cl_upper_to_orig[mapped.upper()]
                return orig_k, cl_gt_map[orig_k]
    return None, None


def align_prediction_and_truth(
    genes: Sequence[str],
    pred_vec: np.ndarray,
    truth_lfc_map: Mapping[str, float],
    padj_map: Optional[Mapping[str, float]] = None,
) -> Tuple[List[str], np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """예측 유전자 벡터와 습식 정답 딕셔너리를 공통 유전자 기준으로 정확히 정렬합니다."""
    pred_arr = np.asarray(pred_vec, dtype=np.float64)
    if pred_arr.shape != (len(genes),):
        raise ValueError("pred_vec 길이와 genes 길이가 일치하지 않습니다.")

    truth_up = {
        str(k).upper(): float(v)
        for k, v in truth_lfc_map.items()
        if v is not None and np.isfinite(float(v))
    }
    padj_up = (
        {
            str(k).upper(): float(v)
            for k, v in padj_map.items()
            if v is not None and np.isfinite(float(v))
        }
        if padj_map is not None
        else None
    )

    common_genes: List[str] = []
    p_list: List[float] = []
    t_list: List[float] = []
    q_list: List[float] = []
    for idx, raw_g in enumerate(genes):
        g = str(raw_g).upper()
        if g in truth_up and np.isfinite(pred_arr[idx]):
            common_genes.append(g)
            p_list.append(float(pred_arr[idx]))
            t_list.append(truth_up[g])
            if padj_up is not None:
                q_list.append(padj_up.get(g, 1.0))

    p_out = np.asarray(p_list, dtype=np.float64)
    t_out = np.asarray(t_list, dtype=np.float64)
    q_out = np.asarray(q_list, dtype=np.float64) if padj_up is not None else None
    return common_genes, p_out, t_out, q_out


def align_multiple_predictions_and_truth(
    genes: Sequence[str],
    predictors: Mapping[str, np.ndarray],
    truth_lfc_map: Mapping[str, float],
    padj_map: Optional[Mapping[str, float]] = None,
) -> Tuple[List[str], Dict[str, np.ndarray], np.ndarray, Optional[np.ndarray]]:
    """여러 예측기 벡터와 습식 정답에 대해 단 하나의 공통 유한 유전자 마스크를 고정해 정렬합니다."""
    pred_arrs: Dict[str, np.ndarray] = {}
    for name, vec in predictors.items():
        arr = np.asarray(vec, dtype=np.float64)
        if arr.shape != (len(genes),):
            raise ValueError(f"예측기 '{name}' 길이({arr.shape})와 genes 길이({len(genes)})가 불일치합니다.")
        pred_arrs[name] = arr

    truth_up = {
        str(k).upper(): float(v)
        for k, v in truth_lfc_map.items()
        if v is not None and np.isfinite(float(v))
    }
    padj_up = (
        {
            str(k).upper(): float(v)
            for k, v in padj_map.items()
            if v is not None and np.isfinite(float(v))
        }
        if padj_map is not None
        else None
    )

    keep_indices: List[int] = []
    common_genes: List[str] = []
    t_list: List[float] = []
    q_list: List[float] = []
    for idx, raw_g in enumerate(genes):
        g = str(raw_g).upper()
        if g not in truth_up:
            continue
        if all(np.isfinite(arr[idx]) for arr in pred_arrs.values()):
            keep_indices.append(idx)
            common_genes.append(g)
            t_list.append(truth_up[g])
            if padj_up is not None:
                q_list.append(padj_up.get(g, 1.0))

    idx_arr = np.asarray(keep_indices, dtype=np.int64)
    aligned_preds = {name: arr[idx_arr] for name, arr in pred_arrs.items()}
    t_out = np.asarray(t_list, dtype=np.float64)
    q_out = np.asarray(q_list, dtype=np.float64) if padj_up is not None else None
    return common_genes, aligned_preds, t_out, q_out


def evaluate_prediction_vs_truth(
    pred_vec: np.ndarray,
    truth_vec: np.ndarray,
    padj_vec: Optional[np.ndarray] = None,
    padj_threshold: float = 0.05,
    top_ks: Sequence[int] = (50, 100),
) -> Dict[str, Any]:
    """정렬된 예측-정답 벡터에서 스케일 불변(ln vs log2) 종합 정확도 지표를 산출합니다.

    - 상수 예측 벡터의 Pearson 상관계수는 `pearson_r_strict=None`(NA)과 `is_constant_pred=True`로 별도 표기합니다.
    - 미발화(0) 예측을 분리하기 위해 `coverage_n`, `coverage_pct`, `emitted_dir_acc_pct`(발화 유전자 조건부 방향 정확도),
      `full_dir_score_pct`(전체 분모 방향 점수)를 함께 산출합니다.
    - Top-K 선택은 NumPy 버전에 무관하게 100% 결정론적인 stable sort(`kind="stable"`)를 사용합니다.
    """
    p = np.asarray(pred_vec, dtype=np.float64)
    t = np.asarray(truth_vec, dtype=np.float64)
    if p.shape != t.shape:
        raise ValueError("pred_vec와 truth_vec 길이가 일치해야 합니다.")
    n = int(p.size)
    if n == 0:
        raise ValueError("공통 유전자가 0개이므로 습식 정답 평가를 수행할 수 없습니다.")

    def _subset_metrics(prefix: str, sp: np.ndarray, st: np.ndarray) -> Dict[str, Any]:
        if sp.size < 2:
            return {
                f"{prefix}_n": float(sp.size),
                f"{prefix}_pearson_r": float("nan"),
                f"{prefix}_pearson_r_strict": None,
                f"{prefix}_is_constant_pred": True,
                f"{prefix}_spearman_rho": float("nan"),
                f"{prefix}_cosine": float("nan"),
                f"{prefix}_dir_acc_pct": float("nan"),
                f"{prefix}_coverage_n": 0,
                f"{prefix}_coverage_pct": 0.0,
                f"{prefix}_emitted_dir_acc_pct": None,
                f"{prefix}_full_dir_score_pct": 0.0,
                f"{prefix}_zscore_rmse": float("nan"),
            }
        r_strict = pearson_r_or_none(sp, st)
        emit = emitted_direction_metrics(sp, st)
        return {
            f"{prefix}_n": float(sp.size),
            f"{prefix}_pearson_r": round(pearson_r(sp, st), 6),
            f"{prefix}_pearson_r_strict": round(r_strict, 6) if r_strict is not None else None,
            f"{prefix}_is_constant_pred": bool(float(np.std(sp)) < 1e-12),
            f"{prefix}_spearman_rho": round(spearman_rho(sp, st), 6),
            f"{prefix}_cosine": round(cosine_sim(sp, st), 6),
            f"{prefix}_dir_acc_pct": round(direction_accuracy_pct(sp, st), 3),
            f"{prefix}_coverage_n": emit["coverage_n"],
            f"{prefix}_coverage_pct": emit["coverage_pct"],
            f"{prefix}_emitted_dir_acc_pct": emit["emitted_dir_acc_pct"],
            f"{prefix}_full_dir_score_pct": emit["full_dir_score_pct"],
            f"{prefix}_zscore_rmse": round(zscore_rmse(sp, st), 6),
        }

    out: Dict[str, Any] = {}
    out.update(_subset_metrics("all", p, t))

    # 유의 DEG(padj < 0.05) 부분집합
    if padj_vec is not None:
        q = np.asarray(padj_vec, dtype=np.float64)
        sig_mask = np.isfinite(q) & (q < padj_threshold)
        out.update(_subset_metrics("sig", p[sig_mask], t[sig_mask]))

    # 정답 |log2FoldChange| 기준 Top-K 유전자 부분집합 (결정론적 stable 동률 해소)
    abs_order = np.argsort(-np.abs(t), kind="stable")
    for k in top_ks:
        kk = min(int(k), n)
        top_idx = abs_order[:kk]
        out.update(_subset_metrics(f"top{k}", p[top_idx], t[top_idx]))
        out[f"top{k}_signed_jaccard"] = round(
            top_k_signed_jaccard_from_vectors(p, t, k=kk), 6
        )

    return out


def compare_five_baselines(
    genes: Sequence[str],
    truth_lfc_map: Mapping[str, float],
    mean_delta_vec: np.ndarray,
    pred_raw_lfc: np.ndarray,
    pred_res_lfc: np.ndarray,
    vehicle_raw_lfc: np.ndarray,
    padj_map: Optional[Mapping[str, float]] = None,
    top_ks: Sequence[int] = (50, 100),
    clipped_mean_delta_vec: Optional[np.ndarray] = None,
) -> Dict[str, Dict[str, Any]]:
    """5대 예측기(+ 선택적 클리핑 일치 평균 기준선)를 단 하나의 고정 공통 유전자 마스크로 대조합니다."""
    zero_vec = np.zeros_like(mean_delta_vec, dtype=np.float64)
    vehicle_cal_vec = np.asarray(pred_raw_lfc, dtype=np.float64) - np.asarray(vehicle_raw_lfc, dtype=np.float64)

    predictors: Dict[str, np.ndarray] = {
        "Zero_Change": zero_vec,
        "Mean_Delta_Global": np.asarray(mean_delta_vec, dtype=np.float64),
        "CellGemma_Raw": np.asarray(pred_raw_lfc, dtype=np.float64),
        "CellGemma_Residual": np.asarray(pred_res_lfc, dtype=np.float64),
        "CellGemma_VehicleCal": vehicle_cal_vec,
    }
    if clipped_mean_delta_vec is not None:
        predictors["Mean_Delta_Global_Clipped"] = np.asarray(clipped_mean_delta_vec, dtype=np.float64)

    _, aligned_preds, t_al, q_al = align_multiple_predictions_and_truth(
        genes, predictors, truth_lfc_map, padj_map
    )
    scorecard: Dict[str, Dict[str, Any]] = {}
    for name, p_al in aligned_preds.items():
        scorecard[name] = evaluate_prediction_vs_truth(p_al, t_al, q_al, top_ks=top_ks)
    return scorecard


def summarize_baseline_comparison(
    per_drug_scorecards: Sequence[Mapping[str, Mapping[str, Any]]],
    candidate_model: str = "CellGemma_VehicleCal",
    reference_model: str = "Mean_Delta_Global",
    metric_key: str = "top50_pearson_r",
    n_boot: int = 10000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """다수 약물에 걸쳐 후보 모델과 기준선의 약물 단위 대응표본 Wilcoxon 및 부트스트랩 95% CI를 산출합니다."""
    cand_vals: List[float] = []
    ref_vals: List[float] = []
    n_excluded_na = 0
    for sc in per_drug_scorecards:
        if candidate_model in sc and reference_model in sc:
            raw_cv = sc[candidate_model].get(metric_key)
            raw_rv = sc[reference_model].get(metric_key)
            if raw_cv is None or raw_rv is None:
                n_excluded_na += 1
                continue
            cv = float(raw_cv)
            rv = float(raw_rv)
            if np.isfinite(cv) and np.isfinite(rv):
                cand_vals.append(cv)
                ref_vals.append(rv)
            else:
                n_excluded_na += 1

    n = len(cand_vals)
    if n == 0:
        return {
            "n_drugs": 0.0,
            "n_excluded_na": int(n_excluded_na),
            "cand_mean": float("nan"),
            "ref_mean": float("nan"),
            "delta_mean": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "n_wins": 0,
            "n_losses": 0,
            "n_ties": 0,
            "win_rate_pct": float("nan"),
            "wilcoxon_p": float("nan"),
        }
    c_arr = np.asarray(cand_vals, dtype=np.float64)
    r_arr = np.asarray(ref_vals, dtype=np.float64)
    diff = c_arr - r_arr
    wins = int(np.sum(diff > 1e-12))
    losses = int(np.sum(diff < -1e-12))
    ties = int(n - wins - losses)
    if np.all(np.abs(diff) < 1e-12) or n < 2:
        pval = 1.0
    else:
        _, pval = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
        pval = float(pval)

    rng = np.random.default_rng(int(seed))
    boots = rng.choice(diff, size=(int(n_boot), n), replace=True).mean(axis=1)
    ci_lo = float(np.percentile(boots, 2.5))
    ci_hi = float(np.percentile(boots, 97.5))

    return {
        "n_drugs": float(n),
        "n_excluded_na": int(n_excluded_na),
        "cand_mean": round(float(np.mean(c_arr)), 6),
        "ref_mean": round(float(np.mean(r_arr)), 6),
        "delta_mean": round(float(np.mean(diff)), 6),
        "ci_low": round(ci_lo, 6),
        "ci_high": round(ci_hi, 6),
        "n_wins": wins,
        "n_losses": losses,
        "n_ties": ties,
        "win_rate_pct": round(float(100.0 * wins / n), 2),
        "wilcoxon_p": round(pval, 6),
    }


def summarize_exp1_clamp_sign_mode(
    per_drug_scorecards: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Exp 1 약물별 스코어카드 목록에서 `clamp_sign` 민감도 비교용 핵심 지표(all/sig/top50/top100, matched-8, 조건부 방향 정확도)를 요약합니다."""
    predictors = (
        "Mean_Delta_Global",
        "Mean_Delta_Global_Clipped",
        "CellGemma_Raw",
        "CellGemma_Residual",
        "CellGemma_VehicleCal",
    )
    metric_keys = ("all_pearson_r", "sig_pearson_r", "top50_pearson_r", "top100_pearson_r")
    mean_by_metric: Dict[str, Dict[str, Optional[float]]] = {}
    for mk in metric_keys:
        row_m: Dict[str, Optional[float]] = {}
        for pred in predictors:
            vals = [
                float(sc[pred][mk])
                for sc in per_drug_scorecards
                if pred in sc and sc[pred].get(mk) is not None and np.isfinite(float(sc[pred][mk]))
            ]
            row_m[pred] = round(float(np.mean(vals)), 6) if vals else None
        mean_by_metric[mk] = row_m

    total_slots = 0
    total_nz = 0
    total_correct = 0
    drug_cond_accs: List[float] = []
    for sc in per_drug_scorecards:
        res_m = sc.get("CellGemma_Residual", {})
        total_slots += int(res_m.get("top50_n", 0))
        cov_n = int(res_m.get("top50_coverage_n", 0))
        total_nz += cov_n
        acc = res_m.get("top50_emitted_dir_acc_pct")
        if acc is not None and np.isfinite(float(acc)) and cov_n > 0:
            total_correct += int(round(cov_n * float(acc) / 100.0))
            drug_cond_accs.append(float(acc))

    return {
        "n_drugs": len(per_drug_scorecards),
        "mean_pearson_r": mean_by_metric,
        "matched_nonconst_top50_residual_vs_mean_delta": summarize_baseline_comparison(
            per_drug_scorecards, "CellGemma_Residual", "Mean_Delta_Global", "top50_pearson_r_strict"
        ),
        "matched_nonconst_top50_vehiclecal_vs_mean_delta": summarize_baseline_comparison(
            per_drug_scorecards, "CellGemma_VehicleCal", "Mean_Delta_Global", "top50_pearson_r_strict"
        ),
        "top50_pooled_conditional_dir_acc": {
            "correct_slots": total_correct,
            "decoded_nonzero_slots": total_nz,
            "total_slots": total_slots,
            "pct": round(100.0 * total_correct / max(1, total_nz), 3) if total_nz > 0 else None,
            "full_dir_score_pct": round(100.0 * total_correct / max(1, total_slots), 3) if total_slots > 0 else 0.0,
        },
        "top50_drug_mean_conditional_dir_acc": {
            "n_drugs": len(drug_cond_accs),
            "pct": round(float(np.mean(drug_cond_accs)), 3) if drug_cond_accs else None,
        },
    }
