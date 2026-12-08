"""30종 약물 x 7종 SMILES 표기 변형 생성, BPE·문자 편집 거리 계산 및 약물 단위 연관 분석 모듈."""

from collections import Counter
from dataclasses import dataclass
import random
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np
from scipy.stats import linregress, pearsonr, spearmanr

from .config import SMILES_VARIANT_NAMES


def levenshtein_distance(seq_a: Sequence[Any], seq_b: Sequence[Any]) -> int:
    """임의의 시퀀스(문자열 또는 BPE 토큰 ID 리스트) 간 정확한 Levenshtein 편집 거리를 계산합니다."""
    m, n = len(seq_a), len(seq_b)
    if m == 0:
        return n
    if n == 0:
        return m
    if m < n:
        seq_a, seq_b = seq_b, seq_a
        m, n = n, m
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        ai = seq_a[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ai == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[n]


def normalized_levenshtein(seq_a: Sequence[Any], seq_b: Sequence[Any]) -> float:
    """[0.0, 1.0] 범위로 정규화된 Levenshtein 편집 거리를 반환합니다."""
    denom = max(len(seq_a), len(seq_b))
    if denom == 0:
        return 0.0
    return float(levenshtein_distance(seq_a, seq_b) / denom)


def multiset_jaccard_distance(seq_a: Sequence[Any], seq_b: Sequence[Any]) -> float:
    """중복 토큰 빈도를 반영한 멀티셋(Bag-of-Tokens) Jaccard 거리(0=동일, 1=완전 불일치)를 계산합니다."""
    ca = Counter(seq_a)
    cb = Counter(seq_b)
    keys = set(ca.keys()) | set(cb.keys())
    if not keys:
        return 0.0
    inter = sum(min(ca[k], cb[k]) for k in keys)
    union = sum(max(ca[k], cb[k]) for k in keys)
    return float(1.0 - inter / max(1, union))


def compute_token_distance_metrics(
    ref_smiles: str,
    var_smiles: str,
    ref_tokens: Sequence[int],
    var_tokens: Sequence[int],
) -> Dict[str, float]:
    """기준 SMILES와 변형 SMILES 간의 BPE 토큰 거리 및 문자열 거리 지표를 계산합니다."""
    max_tok = max(len(ref_tokens), len(var_tokens), 1)
    return {
        "ref_n_tokens": float(len(ref_tokens)),
        "var_n_tokens": float(len(var_tokens)),
        "bpe_lev": float(levenshtein_distance(ref_tokens, var_tokens)),
        "bpe_norm_lev": normalized_levenshtein(ref_tokens, var_tokens),
        "bpe_multiset_jaccard": multiset_jaccard_distance(ref_tokens, var_tokens),
        "tok_len_delta_ratio": float(abs(len(ref_tokens) - len(var_tokens)) / max_tok),
        "char_norm_lev": normalized_levenshtein(ref_smiles, var_smiles),
        "exact_string_match": float(1.0 if ref_smiles == var_smiles else 0.0),
    }


def analyze_bpe_distance_root_cause(
    records: Sequence[Mapping[str, Any]],
    distance_cols: Sequence[str] = (
        "bpe_norm_lev",
        "bpe_multiset_jaccard",
        "char_norm_lev",
        "tok_len_delta_ratio",
    ),
    target_cols: Sequence[str] = ("collapse_1_minus_r_res", "sign_flip_pct"),
    exclude_exact_matches: bool = True,
    allowed_variant_groups: Optional[Sequence[str]] = None,
) -> Dict[str, Dict[str, float]]:
    """BPE 토큰 거리와 전사체 붕괴 지표 간의 Spearman/Pearson/OLS 원인 회귀를 수행합니다."""
    allowed_set = set(allowed_variant_groups) if allowed_variant_groups is not None else None
    filtered = [
        r for r in records
        if (not exclude_exact_matches or (r.get("exact_string_match") is None or float(r.get("exact_string_match", 0.0)) < 0.5))
        and (allowed_set is None or str(r.get("variant_group", "")) in allowed_set)
    ]
    results: Dict[str, Dict[str, float]] = {}
    for dcol in distance_cols:
        for tcol in target_cols:
            pairs = [
                (float(r[dcol]), float(r[tcol]))
                for r in filtered
                if dcol in r and tcol in r
                and r[dcol] is not None and r[tcol] is not None
                and np.isfinite(float(r[dcol])) and np.isfinite(float(r[tcol]))
            ]
            key = f"{dcol}__vs__{tcol}"
            if len(pairs) < 3:
                results[key] = {
                    "n": float(len(pairs)),
                    "spearman_rho": float("nan"),
                    "spearman_p": float("nan"),
                    "pearson_r": float("nan"),
                    "pearson_p": float("nan"),
                    "ols_slope": float("nan"),
                    "ols_r2": float("nan"),
                }
                continue
            xs = np.array([p[0] for p in pairs], dtype=np.float64)
            ys = np.array([p[1] for p in pairs], dtype=np.float64)
            if float(np.std(xs)) < 1e-12 or float(np.std(ys)) < 1e-12:
                results[key] = {
                    "n": float(len(pairs)),
                    "spearman_rho": 0.0,
                    "spearman_p": 1.0,
                    "pearson_r": 0.0,
                    "pearson_p": 1.0,
                    "ols_slope": 0.0,
                    "ols_r2": 0.0,
                }
                continue
            sp = spearmanr(xs, ys)
            pr = pearsonr(xs, ys)
            lr = linregress(xs, ys)
            results[key] = {
                "n": float(len(pairs)),
                "spearman_rho": float(sp.statistic),
                "spearman_p": float(sp.pvalue),
                "pearson_r": float(pr.statistic),
                "pearson_p": float(pr.pvalue),
                "ols_slope": float(lr.slope),
                "ols_r2": float(lr.rvalue ** 2),
            }
    return results


def analyze_bpe_drug_level(
    records: Sequence[Mapping[str, Any]],
    distance_cols: Sequence[str] = (
        "bpe_norm_lev",
        "bpe_multiset_jaccard",
        "char_norm_lev",
        "tok_len_delta_ratio",
    ),
    target_cols: Sequence[str] = ("collapse_1_minus_r_res", "sign_flip_pct"),
    exclude_exact_matches: bool = True,
    allowed_variant_groups: Optional[Sequence[str]] = ("exact_isomer",),
    drug_key: str = "drug",
    n_perm: int = 10000,
    n_boot: int = 10000,
    seed: int = 2026,
) -> Dict[str, Dict[str, Any]]:
    """약물 단위로 집계해 유사반복(pseudoreplication)을 제거한 Spearman, 순열 p, 부트스트랩 95% CI를 산출합니다."""
    allowed_set = set(allowed_variant_groups) if allowed_variant_groups is not None else None
    filtered = [
        r for r in records
        if (not exclude_exact_matches or (r.get("exact_string_match") is None or float(r.get("exact_string_match", 0.0)) < 0.5))
        and (allowed_set is None or str(r.get("variant_group", "")) in allowed_set)
        and drug_key in r
    ]

    by_drug: Dict[str, List[Mapping[str, Any]]] = {}
    for rec in filtered:
        by_drug.setdefault(str(rec[drug_key]), []).append(rec)
    drug_names = sorted(by_drug.keys())

    def _rank_vec(arr: np.ndarray) -> np.ndarray:
        from scipy.stats import rankdata
        rk = rankdata(arr, method="average")
        rk = rk - np.mean(rk)
        norm = float(np.linalg.norm(rk))
        return rk / norm if norm > 1e-12 else np.zeros_like(rk)

    results: Dict[str, Dict[str, Any]] = {}
    for dcol in distance_cols:
        for tcol in target_cols:
            xs_list: List[float] = []
            ys_list: List[float] = []
            for dname in drug_names:
                d_vals = [
                    float(r[dcol])
                    for r in by_drug[dname]
                    if dcol in r and r[dcol] is not None and np.isfinite(float(r[dcol]))
                ]
                t_vals = [
                    float(r[tcol])
                    for r in by_drug[dname]
                    if tcol in r and r[tcol] is not None and np.isfinite(float(r[tcol]))
                ]
                if d_vals and t_vals:
                    xs_list.append(float(np.mean(d_vals)))
                    ys_list.append(float(np.mean(t_vals)))

            key = f"{dcol}__vs__{tcol}"
            n_drugs = len(xs_list)
            if n_drugs < 4:
                results[key] = {
                    "n_drugs": n_drugs,
                    "n_rows": len(filtered),
                    "spearman_rho": None,
                    "perm_p_two_sided": None,
                    "boot_ci_low": None,
                    "boot_ci_high": None,
                    "pearson_r": None,
                    "ols_slope": None,
                    "ols_r2": None,
                }
                continue

            xs = np.asarray(xs_list, dtype=np.float64)
            ys = np.asarray(ys_list, dtype=np.float64)
            if float(np.std(xs)) < 1e-12 or float(np.std(ys)) < 1e-12:
                results[key] = {
                    "n_drugs": n_drugs,
                    "n_rows": len(filtered),
                    "spearman_rho": 0.0,
                    "perm_p_two_sided": 1.0,
                    "boot_ci_low": 0.0,
                    "boot_ci_high": 0.0,
                    "pearson_r": 0.0,
                    "ols_slope": 0.0,
                    "ols_r2": 0.0,
                }
                continue

            sp = spearmanr(xs, ys)
            obs_rho = float(sp.statistic)
            pr = pearsonr(xs, ys)
            lr = linregress(xs, ys)

            # 약물 단위 순열 검정 (양측, Add-one 보정)
            rng_p = np.random.default_rng(int(seed))
            rx = _rank_vec(xs)
            ry = _rank_vec(ys)
            exceed = 0
            for _ in range(int(n_perm)):
                perm_rho = float(np.dot(rx, rng_p.permutation(ry)))
                if abs(perm_rho) >= abs(obs_rho) - 1e-12:
                    exceed += 1
            perm_p = float((exceed + 1) / (int(n_perm) + 1))

            # 약물 단위 부트스트랩 95% CI
            rng_b = np.random.default_rng(int(seed) + 17)
            boot_rhos: List[float] = []
            for _ in range(int(n_boot)):
                idx = rng_b.integers(0, n_drugs, size=n_drugs)
                bx = xs[idx]
                by = ys[idx]
                if float(np.std(bx)) < 1e-12 or float(np.std(by)) < 1e-12:
                    continue
                br = float(spearmanr(bx, by).statistic)
                if np.isfinite(br):
                    boot_rhos.append(br)
            ci_lo = float(np.percentile(boot_rhos, 2.5)) if boot_rhos else float("nan")
            ci_hi = float(np.percentile(boot_rhos, 97.5)) if boot_rhos else float("nan")

            results[key] = {
                "n_drugs": n_drugs,
                "n_rows": len(filtered),
                "spearman_rho": round(obs_rho, 6),
                "perm_p_two_sided": round(perm_p, 6),
                "boot_ci_low": round(ci_lo, 6) if np.isfinite(ci_lo) else None,
                "boot_ci_high": round(ci_hi, 6) if np.isfinite(ci_hi) else None,
                "pearson_r": round(float(pr.statistic), 6),
                "ols_slope": round(float(lr.slope), 6),
                "ols_r2": round(float(lr.rvalue ** 2), 6),
            }
    return results


def deduplicate_exp2_rows(
    records: Sequence[Mapping[str, Any]],
    smiles_map: Optional[Mapping[Tuple[Any, ...], str]] = None,
    exclude_exact_matches: bool = True,
    allowed_variant_groups: Optional[Sequence[str]] = ("exact_isomer",),
) -> List[Dict[str, Any]]:
    """Exp 2 변형 행에서 동일 `(drug, cell_idx, smiles)` 중복(예: 비방향족 약물의 PubChem_Kek == RDKit_Arom)을 제거합니다."""
    allowed_set = set(allowed_variant_groups) if allowed_variant_groups is not None else None
    seen: set = set()
    unique_rows: List[Dict[str, Any]] = []
    for rec in records:
        if exclude_exact_matches and rec.get("exact_string_match") is not None:
            if float(rec.get("exact_string_match", 0.0)) >= 0.5:
                continue
        if allowed_set is not None and str(rec.get("variant_group", "")) not in allowed_set:
            continue
        drug = str(rec.get("drug", ""))
        cell_idx = int(rec.get("cell_idx", 0))
        variant = str(rec.get("variant", ""))
        smi = rec.get("smiles")
        if (smi is None or not str(smi).strip()) and smiles_map is not None:
            smi = smiles_map.get((drug, cell_idx, variant)) or smiles_map.get((drug, variant))
        dedup_key = (drug, cell_idx, str(smi) if smi is not None and str(smi).strip() else f"__VAR__{variant}")
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        unique_rows.append(dict(rec))
    return unique_rows


def summarize_exp2_aromatic_stratification(
    records: Sequence[Mapping[str, Any]],
    aromatic_drugs: Sequence[str],
    non_aromatic_drugs: Sequence[str],
    metric_cols: Sequence[str] = ("r_res", "r_full", "jac100", "sign_flip_pct", "bpe_norm_lev"),
) -> Dict[str, Any]:
    """Exp 2 결과를 방향족 결합 보유 약물군과 비방향족 약물군으로 층화해 변형별 평균을 집계합니다."""
    strata_sets = {
        "aromatic": set(str(d) for d in aromatic_drugs),
        "non_aromatic": set(str(d) for d in non_aromatic_drugs),
    }
    summary: Dict[str, Any] = {}
    for label, dset in strata_sets.items():
        sub = [r for r in records if str(r.get("drug", "")) in dset]
        by_var: Dict[str, List[Mapping[str, Any]]] = {}
        for r in sub:
            by_var.setdefault(str(r.get("variant", "")), []).append(r)
        var_means: Dict[str, Dict[str, float]] = {}
        for vname in sorted(by_var.keys()):
            vrows = by_var[vname]
            vm: Dict[str, float] = {}
            for col in metric_cols:
                vals = [
                    float(r[col])
                    for r in vrows
                    if col in r and r[col] is not None and np.isfinite(float(r[col]))
                ]
                if vals:
                    vm[col] = round(float(np.mean(vals)), 4)
            var_means[vname] = vm
        summary[label] = {
            "n_drugs": len({str(r.get("drug", "")) for r in sub}),
            "n_rows": len(sub),
            "variant_means": var_means,
        }
    return summary


def build_seven_smiles_variants(
    tahoe_orig_smiles: str,
    seed_base: int,
    max_rand_attempts: int = 80,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """RDKit을 사용해 단일 분자의 7종 SMILES 변형과 분자 서술자를 결정론적으로 생성합니다.

    변형 7종:
      1. Tahoe_Orig  (원문 문자열)
      2. RDKit_Arom  (RDKit 방향족 정규 이성질체 SMILES)
      3. PubChem_Kek (RDKit으로 생성한 PubChem 스타일 Kekule 정규 이성질체 SMILES)
      4. NoStereo    (입체화학 제거 절제 SMILES — stereochem_ablation으로 분리 표기)
      5-7. Rand1-3   (원자 번호 무작위 재배열 비정규 유효 SMILES 3종)
    """
    from rdkit import Chem

    mol = Chem.MolFromSmiles(tahoe_orig_smiles)
    if mol is None:
        raise ValueError(f"RDKit으로 파싱할 수 없는 SMILES입니다: {tahoe_orig_smiles}")

    rdkit_arom = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)

    mol_k = Chem.Mol(mol)
    Chem.Kekulize(mol_k, clearAromaticFlags=True)
    pubchem_kek = Chem.MolToSmiles(
        mol_k, canonical=True, isomericSmiles=True, kekuleSmiles=True
    )
    # 수학적 동일 분자 왕복 검증
    rt_kek = Chem.MolToSmiles(Chem.MolFromSmiles(pubchem_kek), canonical=True, isomericSmiles=True)
    if rt_kek != rdkit_arom:
        raise AssertionError(f"Kekule 왕복 정규화 불일치: {pubchem_kek} -> {rt_kek} != {rdkit_arom}")

    no_stereo = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)

    # 가능한 경우 InChIKey로 추가 검증
    try:
        ref_inchikey = Chem.MolToInchiKey(mol)
    except Exception:
        ref_inchikey = ""

    rands: List[str] = []
    n_distinct_rands = 0
    seen = {tahoe_orig_smiles, rdkit_arom, pubchem_kek, no_stereo}
    n_atoms = mol.GetNumAtoms()
    for k in range(3):
        rng = random.Random(int(seed_base) + k * 77 + 13)
        chosen: Optional[str] = None
        for _ in range(max_rand_attempts):
            perm = list(range(n_atoms))
            rng.shuffle(perm)
            renum = Chem.RenumberAtoms(mol, perm)
            cand = Chem.MolToSmiles(renum, canonical=False, isomericSmiles=True)
            cand_mol = Chem.MolFromSmiles(cand)
            if cand_mol is None:
                continue
            rt_cand = Chem.MolToSmiles(cand_mol, canonical=True, isomericSmiles=True)
            if rt_cand != rdkit_arom:
                # 일부 대칭/이중결합 RDKit 재배열 불일치는 해당 시도를 건너뛰고 재시도
                continue
            if ref_inchikey:
                try:
                    if Chem.MolToInchiKey(cand_mol) != ref_inchikey:
                        continue
                except Exception:
                    pass
            if cand not in seen:
                chosen = cand
                seen.add(cand)
                n_distinct_rands += 1
                break
        rands.append(chosen if chosen is not None else rdkit_arom)

    n_heavy = int(mol.GetNumHeavyAtoms())
    n_arom_atoms = int(sum(1 for a in mol.GetAtoms() if a.GetIsAromatic()))
    chiral_centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
    n_chiral = int(len(chiral_centers))
    n_rings = int(mol.GetRingInfo().NumRings())

    descriptors = {
        "n_heavy_atoms": n_heavy,
        "n_aromatic_atoms": n_arom_atoms,
        "aromatic_frac": round(float(n_arom_atoms / max(1, n_heavy)), 4),
        "n_chiral_centers": n_chiral,
        "n_rings": n_rings,
        "has_aromatic_bonds": bool(pubchem_kek != rdkit_arom),
        "has_stereocenters": bool(no_stereo != rdkit_arom),
        "tahoe_equals_rdkit_arom": bool(tahoe_orig_smiles == rdkit_arom),
        "tahoe_equals_pubchem_kek": bool(tahoe_orig_smiles == pubchem_kek),
        "n_distinct_rands": int(n_distinct_rands),
        "inchikey": ref_inchikey,
    }

    raw_pairs = [
        ("Tahoe_Orig", tahoe_orig_smiles, "exact_isomer"),
        ("RDKit_Arom", rdkit_arom, "exact_isomer"),
        ("PubChem_Kek", pubchem_kek, "exact_isomer"),
        ("NoStereo", no_stereo, "stereochem_ablation"),
        ("Rand1", rands[0], "exact_isomer"),
        ("Rand2", rands[1], "exact_isomer"),
        ("Rand3", rands[2], "exact_isomer"),
    ]
    variants: List[Dict[str, Any]] = []
    for v_name, v_smi, v_group in raw_pairs:
        variants.append({
            "variant": v_name,
            "smiles": v_smi,
            "variant_group": v_group,
            "equals_tahoe_orig": bool(v_smi == tahoe_orig_smiles),
            "equals_rdkit_arom": bool(v_smi == rdkit_arom),
            "roundtrip_verified": True if v_group == "exact_isomer" else False,
        })
    assert tuple(v["variant"] for v in variants) == SMILES_VARIANT_NAMES
    return variants, descriptors


def select_diverse_drugs_greedy(
    candidates: Sequence[Mapping[str, Any]],
    required_names: Sequence[str],
    n_total: int = 30,
    feature_keys: Sequence[str] = (
        "aromatic_frac",
        "n_heavy_atoms",
        "n_chiral_centers",
        "n_rings",
        "smiles_len",
    ),
) -> List[Dict[str, Any]]:
    """필수 약물을 우선 포함하고 잔여 슬롯을 서술자 공간 최원점(Farthest-Point) 탐욕법으로 선정합니다.

    결정론적 동률 해소(약물명 알파벳순)를 적용해 동일 후보 목록에서 항상 동일한 30종을 반환합니다.
    """
    if n_total <= 0 or not candidates:
        return []

    by_upper = {str(c["drug"]).upper(): dict(c) for c in candidates}
    selected: List[Dict[str, Any]] = []
    selected_keys = set()

    for req in required_names:
        key = str(req).upper()
        if key in by_upper and key not in selected_keys:
            selected.append(by_upper[key])
            selected_keys.add(key)

    if len(selected) >= n_total:
        return selected[:n_total]

    pool = sorted(
        [dict(c) for k, c in by_upper.items() if k not in selected_keys],
        key=lambda x: str(x["drug"]).upper(),
    )
    if not pool:
        return selected

    all_items = selected + pool
    mat = np.array(
        [[float(it.get(fk, 0.0)) for fk in feature_keys] for it in all_items],
        dtype=np.float64,
    )
    mean = mat.mean(axis=0)
    std = np.where(mat.std(axis=0) > 1e-12, mat.std(axis=0), 1.0)
    zmat = (mat - mean) / std

    sel_indices = list(range(len(selected)))
    rem_indices = list(range(len(selected), len(all_items)))

    if not sel_indices and rem_indices:
        # 필수 약물이 하나도 없으면 중심에서 가장 가까운 후보 대신 첫 번째 정렬 후보로 결정론적 시작
        sel_indices.append(rem_indices.pop(0))

    while len(sel_indices) < n_total and rem_indices:
        sel_vecs = zmat[sel_indices]
        best_pos = 0
        best_min_dist = -1.0
        for pos, idx in enumerate(rem_indices):
            dists = np.linalg.norm(sel_vecs - zmat[idx], axis=1)
            min_d = float(np.min(dists))
            if min_d > best_min_dist + 1e-12:
                best_min_dist = min_d
                best_pos = pos
        chosen_idx = rem_indices.pop(best_pos)
        sel_indices.append(chosen_idx)

    return [all_items[i] for i in sel_indices]
