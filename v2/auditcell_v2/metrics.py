"""전사체 예측 일치도, 부호 반전율, 경로 점수, 방향 정확도 지표 모듈."""

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple
import numpy as np
from scipy.stats import spearmanr


def _validate_pair(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    arr_a = np.asarray(a, dtype=np.float64).reshape(-1)
    arr_b = np.asarray(b, dtype=np.float64).reshape(-1)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"벡터 길이가 불일치합니다: {arr_a.shape} vs {arr_b.shape}")
    if np.any(~np.isfinite(arr_a)) or np.any(~np.isfinite(arr_b)):
        raise ValueError("입력 벡터에 NaN 또는 Inf가 포함되어 있습니다.")
    return arr_a, arr_b


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    """두 벡터의 피어슨 상관계수를 반환합니다(상수/빈 벡터 시 0.0)."""
    arr_a, arr_b = _validate_pair(a, b)
    if arr_a.size < 2:
        return 0.0
    if float(np.std(arr_a)) < 1e-12 or float(np.std(arr_b)) < 1e-12:
        return 0.0
    val = float(np.corrcoef(arr_a, arr_b)[0, 1])
    return 0.0 if not np.isfinite(val) else val


def pearson_r_or_none(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    """상수·빈 벡터를 0.0과 구분해 None(NA)으로 반환하는 엄격한 피어슨 상관계수입니다."""
    arr_a, arr_b = _validate_pair(a, b)
    if arr_a.size < 2:
        return None
    if float(np.std(arr_a)) < 1e-12 or float(np.std(arr_b)) < 1e-12:
        return None
    val = float(np.corrcoef(arr_a, arr_b)[0, 1])
    return None if not np.isfinite(val) else val


def residual_pearson_r(a: np.ndarray, b: np.ndarray, zero_tol: float = 1e-12) -> float:
    """잔차 벡터 간 피어슨 상관계수를 계산하되, 둘 다 영벡터(잔차 없음)이면 1.0으로 처리합니다."""
    arr_a, arr_b = _validate_pair(a, b)
    if float(np.linalg.norm(arr_a)) < zero_tol and float(np.linalg.norm(arr_b)) < zero_tol:
        return 1.0
    return pearson_r(arr_a, arr_b)


def spearman_rho(a: np.ndarray, b: np.ndarray) -> float:
    """두 벡터의 스피어만 순위 상관계수를 반환합니다(상수/빈 벡터 시 0.0)."""
    arr_a, arr_b = _validate_pair(a, b)
    if arr_a.size < 2:
        return 0.0
    if float(np.std(arr_a)) < 1e-12 or float(np.std(arr_b)) < 1e-12:
        return 0.0
    res = spearmanr(arr_a, arr_b)
    val = float(res.statistic)
    return 0.0 if not np.isfinite(val) else val


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """두 벡터의 코사인 유사도를 반환합니다(영벡터 시 0.0)."""
    arr_a, arr_b = _validate_pair(a, b)
    if arr_a.size == 0:
        return 0.0
    na = float(np.linalg.norm(arr_a))
    nb = float(np.linalg.norm(arr_b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(arr_a, arr_b) / (na * nb))


def jaccard_signed(
    up1: Sequence[str],
    dn1: Sequence[str],
    up2: Sequence[str],
    dn2: Sequence[str],
    k: int = 100,
) -> float:
    """상위 k개 상승/하락 유전자 집합의 부호 포함 Jaccard 유사도를 계산합니다."""
    s1 = {f"+{g.upper()}" for g in up1[:k]} | {f"-{g.upper()}" for g in dn1[:k]}
    s2 = {f"+{g.upper()}" for g in up2[:k]} | {f"-{g.upper()}" for g in dn2[:k]}
    if not s1 and not s2:
        return 1.0
    return float(len(s1 & s2) / max(1, len(s1 | s2)))


def sign_flip_rate(
    up1: Sequence[str],
    dn1: Sequence[str],
    up2: Sequence[str],
    dn2: Sequence[str],
) -> float:
    """공통으로 예측된 잔차 유전자 중 부호가 뒤집힌 비율(%)을 계산합니다."""
    m1 = {g.upper(): 1 for g in up1}
    m1.update({g.upper(): -1 for g in dn1})
    m2 = {g.upper(): 1 for g in up2}
    m2.update({g.upper(): -1 for g in dn2})
    common = set(m1.keys()) & set(m2.keys())
    if not common:
        return 0.0
    flips = sum(1 for g in common if m1[g] != m2[g])
    return float(100.0 * flips / len(common))


def direction_accuracy_pct(
    pred: np.ndarray,
    truth: np.ndarray,
    truth_eps: float = 1e-6,
) -> float:
    """정답 변화량이 truth_eps 초과인 유전자에서 전체 방향 점수(%)를 계산합니다.

    예측값이 정확히 0이면 방향 일치(0 != +/-1)로 인정하지 않습니다(Zero baseline = 0%).
    """
    p, t = _validate_pair(pred, truth)
    mask = np.abs(t) > truth_eps
    if not np.any(mask):
        return 0.0
    p_sign = np.sign(p[mask])
    t_sign = np.sign(t[mask])
    return float(100.0 * np.mean(p_sign == t_sign))


def emitted_direction_metrics(
    pred: np.ndarray,
    truth: np.ndarray,
    pred_eps: float = 1e-12,
    truth_eps: float = 1e-6,
) -> Dict[str, Any]:
    """미발화(0) 예측을 분리해 커버리지와 발화 유전자 조건부 방향 정확도를 함께 산출합니다."""
    p, t = _validate_pair(pred, truth)
    valid_t = np.abs(t) > truth_eps
    n_truth = int(np.sum(valid_t))
    if n_truth == 0:
        return {
            "n_truth": 0,
            "coverage_n": 0,
            "coverage_pct": 0.0,
            "emitted_correct_n": 0,
            "emitted_dir_acc_pct": None,
            "full_dir_score_pct": 0.0,
        }
    pt = p[valid_t]
    tt = t[valid_t]
    emitted = np.abs(pt) > pred_eps
    cov_n = int(np.sum(emitted))
    correct_n = int(np.sum(np.sign(pt[emitted]) == np.sign(tt[emitted]))) if cov_n > 0 else 0
    return {
        "n_truth": n_truth,
        "coverage_n": cov_n,
        "coverage_pct": round(float(100.0 * cov_n / n_truth), 3),
        "emitted_correct_n": correct_n,
        "emitted_dir_acc_pct": round(float(100.0 * correct_n / cov_n), 3) if cov_n > 0 else None,
        "full_dir_score_pct": round(float(100.0 * correct_n / n_truth), 3),
    }


def zscore_rmse(pred: np.ndarray, truth: np.ndarray) -> float:
    """로그 밑(ln vs log2) 스케일 차이에 불변인 z-점수 표준화 RMSE를 계산합니다."""
    p, t = _validate_pair(pred, truth)
    if p.size < 2:
        return float("nan")
    sp = float(np.std(p))
    st = float(np.std(t))
    if st < 1e-12:
        return float("nan")
    tz = (t - float(np.mean(t))) / st
    if sp < 1e-12:
        pz = np.zeros_like(tz)
    else:
        pz = (p - float(np.mean(p))) / sp
    return float(np.sqrt(np.mean((pz - tz) ** 2)))


def top_k_signed_jaccard_from_vectors(
    pred: np.ndarray,
    truth: np.ndarray,
    k: int = 50,
    eps: float = 1e-12,
) -> float:
    """연속 LFC 벡터에서 |LFC| 상위 k개 유전자의 부호 포함 Jaccard 유사도를 계산합니다."""
    p, t = _validate_pair(pred, truth)
    n = p.size
    if n == 0 or k <= 0:
        return 0.0
    kk = min(k, n)

    def _top_signed_set(vec: np.ndarray) -> set:
        nz = np.where(np.abs(vec) > eps)[0]
        if nz.size == 0:
            return set()
        order = nz[np.argsort(np.abs(vec[nz]))[::-1][:kk]]
        return {(int(i), 1 if vec[i] > 0 else -1) for i in order}

    sp = _top_signed_set(p)
    st = _top_signed_set(t)
    if not sp and not st:
        return 1.0
    return float(len(sp & st) / max(1, len(sp | st)))


def compute_pathway_scores(
    pred_lfc: np.ndarray,
    genes: Sequence[str],
    pathway_modules: Mapping[str, Sequence[str]],
    watch_genes: Sequence[str] = ("B2M", "HLA-B", "STAT1", "GAPDH", "SERPINE1"),
) -> Dict[str, float]:
    """단일 세포 LFC 벡터에서 5대 경로 모듈 평균과 핵심 개별 유전자 값을 추출합니다."""
    lfc = np.asarray(pred_lfc, dtype=np.float64)
    g2i = {str(g).upper(): i for i, g in enumerate(genes)}
    scores: Dict[str, float] = {}
    for mod_name, mod_genes in pathway_modules.items():
        idxs = [g2i[g.upper()] for g in mod_genes if g.upper() in g2i]
        scores[mod_name] = float(np.mean(lfc[idxs])) if idxs else float("nan")
    for wg in watch_genes:
        key = wg.upper()
        scores[key] = float(lfc[g2i[key]]) if key in g2i else float("nan")
    return scores
