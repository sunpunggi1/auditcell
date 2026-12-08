"""대응표본 Wilcoxon, 10,000-부트스트랩 95% CI, Cohen's dz, BH-FDR 및 층화 통계 모듈."""

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Sequence, Tuple
import numpy as np
from scipy.stats import wilcoxon


@dataclass(frozen=True)
class PairedStatResult:
    """대응표본 비모수 검정 결과 구조체."""

    n: int
    delta_mean: float
    delta_sd: float
    ci_low: float
    ci_high: float
    cohens_dz: float
    wilcoxon_p: float
    n_neg: int
    n_pos: int
    n_zero: int


def paired_wilcoxon_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    n_boot: int = 10000,
    seed: int = 2026,
    zero_tol: float = 1e-9,
) -> PairedStatResult:
    """두 대응 표본(a - b)의 양측 Wilcoxon 부호순위 검정(SciPy 기본 method='auto': 동률·대표본 시 동률 보정 정규근사), 95% 부트스트랩 CI, Cohen's dz를 계산합니다."""
    arr_a = np.asarray(a, dtype=np.float64).reshape(-1)
    arr_b = np.asarray(b, dtype=np.float64).reshape(-1)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"대응 표본 길이가 일치하지 않습니다: {arr_a.shape} vs {arr_b.shape}")
    n = int(arr_a.size)
    if n < 2:
        raise ValueError(f"대응표본 검정에는 최소 n>=2가 필요합니다(입력 n={n}).")
    if np.any(~np.isfinite(arr_a)) or np.any(~np.isfinite(arr_b)):
        raise ValueError("대응 표본 입력에 NaN 또는 Inf가 포함되어 있습니다.")

    diff = arr_a - arr_b
    mean_d = float(np.mean(diff))
    sd_d = float(np.std(diff, ddof=1))
    dz = float(mean_d / sd_d) if sd_d > 1e-12 else 0.0

    n_neg = int(np.sum(diff < -zero_tol))
    n_pos = int(np.sum(diff > zero_tol))
    n_zero = int(n - n_neg - n_pos)

    if np.all(np.abs(diff) < 1e-12):
        pval = 1.0
    else:
        _, pval = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
        pval = float(pval)

    rng = np.random.default_rng(int(seed))
    boots = rng.choice(diff, size=(int(n_boot), n), replace=True).mean(axis=1)
    ci_lo = float(np.percentile(boots, 2.5))
    ci_hi = float(np.percentile(boots, 97.5))

    return PairedStatResult(
        n=n,
        delta_mean=mean_d,
        delta_sd=sd_d,
        ci_low=ci_lo,
        ci_high=ci_hi,
        cohens_dz=dz,
        wilcoxon_p=pval,
        n_neg=n_neg,
        n_pos=n_pos,
        n_zero=n_zero,
    )


def benjamini_hochberg(pvalues: Sequence[float]) -> List[float]:
    """Benjamini-Hochberg 다중검정 FDR 보정값을 단조 비감소 순서로 계산합니다."""
    m = len(pvalues)
    if m == 0:
        return []
    p_arr = np.asarray(pvalues, dtype=np.float64)
    if np.any(~np.isfinite(p_arr)) or np.any(p_arr < 0.0) or np.any(p_arr > 1.0):
        raise ValueError("모든 p-value는 [0.0, 1.0] 범위의 유한 실수여야 합니다.")

    order = np.argsort(p_arr)
    fdr = np.empty(m, dtype=np.float64)
    running_min = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = int(order[rank_rev])
        val = float(p_arr[idx]) * m / (rank_rev + 1)
        running_min = min(running_min, val)
        fdr[idx] = min(1.0, max(0.0, running_min))
    return [float(x) for x in fdr]


def run_hypothesis_battery(
    records: Sequence[Mapping[str, Any]],
    hypothesis_tests: Sequence[Tuple[str, str, str, str]],
    cell_key: str = "cell_idx",
    cond_key: str = "cond",
    n_boot: int = 10000,
    seed: int = 2026,
) -> List[Dict[str, Any]]:
    """사전 등록된 가설 목록에 대해 대응표본 통계표와 BH-FDR을 일괄 생성합니다."""
    by_cond: Dict[str, Dict[Any, Mapping[str, Any]]] = {}
    for rec in records:
        c = str(rec[cond_key])
        by_cond.setdefault(c, {})[rec[cell_key]] = rec

    rows: List[Dict[str, Any]] = []
    for cond_a, cond_b, metric, label in hypothesis_tests:
        map_a = by_cond.get(cond_a, {})
        map_b = by_cond.get(cond_b, {})
        common_cells = sorted(set(map_a.keys()) & set(map_b.keys()))
        if len(common_cells) < 2:
            raise ValueError(
                f"조건 '{cond_a}' vs '{cond_b}'의 공통 세포 수가 부족합니다(n={len(common_cells)})."
            )
        raw_a = [map_a[cid].get(metric) for cid in common_cells]
        raw_b = [map_b[cid].get(metric) for cid in common_cells]
        if any(v is None for v in raw_a) or any(v is None for v in raw_b):
            raise ValueError(f"조건 '{cond_a}' vs '{cond_b}' 지표 '{metric}'에 결측값(None)이 있습니다.")
        vals_a = [float(v) for v in raw_a]
        vals_b = [float(v) for v in raw_b]
        st = paired_wilcoxon_bootstrap(vals_a, vals_b, n_boot=n_boot, seed=seed)
        rows.append({
            "comparison": label,
            "cond_a": cond_a,
            "cond_b": cond_b,
            "metric": metric,
            "n": st.n,
            "delta_mean": round(st.delta_mean, 6),
            "delta_sd": round(st.delta_sd, 6),
            "ci_low": round(st.ci_low, 6),
            "ci_high": round(st.ci_high, 6),
            "cohens_dz": round(st.cohens_dz, 4),
            "n_neg": st.n_neg,
            "n_pos": st.n_pos,
            "n_zero": st.n_zero,
            "wilcoxon_p": st.wilcoxon_p,
        })

    fdrs = benjamini_hochberg([r["wilcoxon_p"] for r in rows])
    for row, fdr_val in zip(rows, fdrs):
        row["bh_fdr"] = fdr_val
    return rows


def run_stratified_paired_analysis(
    records: Sequence[Mapping[str, Any]],
    group_key: str,
    cond_a: str,
    cond_b: str,
    metric: str,
    cell_key: str = "cell_idx",
    cond_key: str = "cond",
    min_group_n: int = 3,
    n_boot: int = 5000,
    seed: int = 2026,
    exclude_unknown: bool = True,
) -> List[Dict[str, Any]]:
    """세포주(Cell_ID_DepMap 등)별 층화 대응표본 통계 요약표를 생성합니다.

    유효한 세포주 메타데이터 없이 모든 행이 'UNKNOWN'으로 묶이는 경우 가짜 단일군 층화를
    방지하기 위해 `exclude_unknown=True`일 때 빈 리스트를 반환합니다.
    """
    groups: Dict[str, List[Mapping[str, Any]]] = {}
    for rec in records:
        g = str(rec.get(group_key, "UNKNOWN")).strip() or "UNKNOWN"
        if exclude_unknown and g.upper() == "UNKNOWN":
            continue
        groups.setdefault(g, []).append(rec)

    rows: List[Dict[str, Any]] = []
    for g_name in sorted(groups.keys()):
        g_recs = groups[g_name]
        map_a = {r[cell_key]: r for r in g_recs if str(r[cond_key]) == cond_a}
        map_b = {r[cell_key]: r for r in g_recs if str(r[cond_key]) == cond_b}
        common = sorted(set(map_a.keys()) & set(map_b.keys()))
        if len(common) < min_group_n:
            continue
        paired_vals = [
            (float(map_a[c][metric]), float(map_b[c][metric]))
            for c in common
            if map_a[c].get(metric) is not None and map_b[c].get(metric) is not None
            and np.isfinite(float(map_a[c][metric])) and np.isfinite(float(map_b[c][metric]))
        ]
        if len(paired_vals) < min_group_n:
            continue
        va = [p[0] for p in paired_vals]
        vb = [p[1] for p in paired_vals]
        st = paired_wilcoxon_bootstrap(va, vb, n_boot=n_boot, seed=seed)
        rows.append({
            "stratum": g_name,
            "n": st.n,
            "delta_mean": round(st.delta_mean, 6),
            "ci_low": round(st.ci_low, 6),
            "ci_high": round(st.ci_high, 6),
            "cohens_dz": round(st.cohens_dz, 4),
            "n_neg": st.n_neg,
            "n_pos": st.n_pos,
            "wilcoxon_p": st.wilcoxon_p,
        })

    if rows:
        fdrs = benjamini_hochberg([r["wilcoxon_p"] for r in rows])
        for row, fdr_val in zip(rows, fdrs):
            row["bh_fdr"] = fdr_val
    return rows


def summarize_exp3a_clamp_sign_sensitivity(
    exp3a_rows: Sequence[Mapping[str, Any]],
    cells_by_idx: Mapping[int, Any],
    decoder: Any,
    input_dim: int,
    pathway_modules: Mapping[str, Sequence[str]],
    hypothesis_tests: Sequence[Tuple[str, str, str, str]],
) -> Dict[str, Any]:
    """Exp 3A 전체(`n=100` greedy + `C0-C9` greedy/`temp=0.7`)에 대해 Stage 2 `clamp_sign=False` vs `True` 민감도표를 산출합니다."""
    from .decoder import reconstruct_expression
    from .metrics import compute_pathway_scores

    target_metrics = ("B2M", "HLA-B", "Immune_Vis", "Mito_OXPHOS", "Hypoxia_Invas", "Stress_ISR", "Lipid_Synth")

    rebuilt: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        "clamp_false": {"greedy": [], "temp0.7": []},
        "clamp_true": {"greedy": [], "temp0.7": []},
    }
    b2m_sign_inv_by_cond: Dict[str, Dict[str, int]] = {}
    total_sv = 0
    rows_with_sv = 0
    max_sv = 0.0

    for row in exp3a_rows:
        cidx = int(row["cell_idx"])
        if cidx not in cells_by_idx:
            continue
        cell = cells_by_idx[cidx]
        mode = str(row.get("decode_mode", "greedy"))
        if mode not in ("greedy", "temp0.7"):
            continue
        txt = str(row.get("text", ""))
        rec_f = reconstruct_expression(txt, cell.genes, cell.ctrl_expr, cell.baseline, decoder, input_dim=input_dim, clamp_sign=False)
        rec_t = reconstruct_expression(txt, cell.genes, cell.ctrl_expr, cell.baseline, decoder, input_dim=input_dim, clamp_sign=True)

        if mode == "greedy":
            total_sv += rec_f.sign_violation_count
            if rec_f.sign_violation_count > 0:
                rows_with_sv += 1
            if rec_f.max_sign_violation > max_sv:
                max_sv = rec_f.max_sign_violation
            cond_tag = str(row.get("cond", ""))
            ent = b2m_sign_inv_by_cond.setdefault(cond_tag, {"n_total": 0, "n_b2m_down_token": 0, "n_b2m_sign_inverted": 0})
            ent["n_total"] += 1
            if "B2M" in rec_f.down:
                ent["n_b2m_down_token"] += 1
            if any(g == "B2M" and sgn == "-" for g, sgn, _ in rec_f.sign_violating_genes):
                ent["n_b2m_sign_inverted"] += 1

        sc_f = compute_pathway_scores(rec_f.pred_lfc, cell.genes, pathway_modules)
        sc_t = compute_pathway_scores(rec_t.pred_lfc, cell.genes, pathway_modules)
        rf = dict(row)
        rt = dict(row)
        for k, v in sc_f.items():
            rf[k] = round(float(v), 6)
        for k, v in sc_t.items():
            rt[k] = round(float(v), 6)
        rebuilt["clamp_false"][mode].append(rf)
        rebuilt["clamp_true"][mode].append(rt)

    def _cond_means(rows_sub: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, float]]:
        by_c: Dict[str, List[Mapping[str, Any]]] = {}
        for r in rows_sub:
            by_c.setdefault(str(r["cond"]), []).append(r)
        res: Dict[str, Dict[str, float]] = {}
        for cname in sorted(by_c.keys()):
            crows = by_c[cname]
            res[cname] = {
                m: round(float(np.mean([float(x[m]) for x in crows if m in x])), 6)
                for m in target_metrics
                if any(m in x for x in crows)
            }
        return res

    g_f = rebuilt["clamp_false"]["greedy"]
    g_t = rebuilt["clamp_true"]["greedy"]
    s_f = rebuilt["clamp_false"]["temp0.7"]
    s_t = rebuilt["clamp_true"]["temp0.7"]

    stoch_cells = sorted({int(r["cell_idx"]) for r in s_f})
    g_f_m10 = [r for r in g_f if int(r["cell_idx"]) in set(stoch_cells)]
    g_t_m10 = [r for r in g_t if int(r["cell_idx"]) in set(stoch_cells)]

    out: Dict[str, Any] = {
        "n100_greedy": {
            "clamp_false_stats": run_hypothesis_battery(g_f, hypothesis_tests) if len(g_f) >= 12 else [],
            "clamp_true_stats": run_hypothesis_battery(g_t, hypothesis_tests) if len(g_t) >= 12 else [],
            "by_condition_means": {
                "clamp_false": _cond_means(g_f),
                "clamp_true": _cond_means(g_t),
            },
        },
        "c0_c9_greedy": {
            "n_cells": len(stoch_cells),
            "clamp_false_stats": run_hypothesis_battery(g_f_m10, hypothesis_tests) if len(g_f_m10) >= 12 else [],
            "clamp_true_stats": run_hypothesis_battery(g_t_m10, hypothesis_tests) if len(g_t_m10) >= 12 else [],
            "by_condition_means": {
                "clamp_false": _cond_means(g_f_m10),
                "clamp_true": _cond_means(g_t_m10),
            },
        },
        "c0_c9_temp07": {
            "n_cells": len(stoch_cells),
            "clamp_false_stats": run_hypothesis_battery(s_f, hypothesis_tests) if len(s_f) >= 12 else [],
            "clamp_true_stats": run_hypothesis_battery(s_t, hypothesis_tests) if len(s_t) >= 12 else [],
            "by_condition_means": {
                "clamp_false": _cond_means(s_f),
                "clamp_true": _cond_means(s_t),
            },
        },
        "sign_violation_audit_greedy": {
            "n_rows": len(g_f),
            "n_rows_with_violation": rows_with_sv,
            "total_sign_violations": total_sv,
            "max_sign_violation": round(float(max_sv), 6),
            "b2m_down_sign_inversions_by_cond": b2m_sign_inv_by_cond,
        },
    }
    return out
