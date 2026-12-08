"""길이 버킷 Left-Padded 배치 추론 엔진 및 Fail-Closed Batch-vs-Single 패리티 게이트."""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np

from .checkpoint import sha256_text
from .config import MODEL_ID, PINNED_COMMIT_SHA, ParityThresholds
from .metrics import jaccard_signed, residual_pearson_r, sign_flip_rate
from .prompts import wrap_gemma_chat_turn


@dataclass(frozen=True)
class ParityGateResult:
    """Batch-vs-Single 패리티 검증 결과 구조체."""

    batch_size: int
    n_probes: int
    passed: bool
    exact_text_match_rate: float
    mean_r_res: float
    min_r_res: float
    mean_r_full: float
    min_r_full: float
    mean_jac100: float
    max_sign_flip_pct: float
    max_abs_lfc_diff: float
    failed_reasons: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def plan_length_buckets(
    items: Sequence[Any],
    token_lengths: Sequence[int],
    batch_size: int,
) -> List[List[Tuple[int, Any]]]:
    """입력 프롬프트 길이순으로 정렬해 패딩 낭비를 최소화하는 결정론적 배치를 구성합니다.

    반환값의 각 원소는 `(원래_인덱스, item)` 튜플 리스트이므로, 추론 후 원래 순서로
    정확히 복원하거나 키별 체크포인트 기록이 가능합니다.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size는 1 이상이어야 합니다(입력: {batch_size}).")
    if len(items) != len(token_lengths):
        raise ValueError("items와 token_lengths의 길이가 일치해야 합니다.")
    if not items:
        return []

    indexed = sorted(
        [(idx, int(length), item) for idx, (item, length) in enumerate(zip(items, token_lengths))],
        key=lambda x: (x[1], x[0]),
    )
    buckets: List[List[Tuple[int, Any]]] = []
    for start in range(0, len(indexed), batch_size):
        chunk = indexed[start : start + batch_size]
        buckets.append([(idx, item) for idx, _, item in chunk])
    return buckets


def evaluate_parity_records(
    single_records: Mapping[str, Mapping[str, Any]],
    batched_records: Mapping[str, Mapping[str, Any]],
    batch_size: int,
    thresholds: ParityThresholds = ParityThresholds(),
) -> ParityGateResult:
    """batch_size=1 기준 결과와 배치 추론 결과를 Fail-Closed 기준으로 정밀 비교합니다.

    각 레코드는 다음 키를 포함해야 합니다:
      - `text` (str)
      - `res_lfc` (1D array-like)
      - `pred_lfc` (1D array-like)
      - `up` (Sequence[str])
      - `down` (Sequence[str])
    """
    keys = sorted(single_records.keys())
    if not keys:
        raise ValueError("패리티 비교 대상 single_records가 비어 있습니다.")
    missing = [k for k in keys if k not in batched_records]
    if missing:
        raise KeyError(f"batched_records에 누락된 프로브 키가 있습니다: {missing}")

    exact_matches = 0
    r_res_list: List[float] = []
    r_full_list: List[float] = []
    jac_list: List[float] = []
    flip_list: List[float] = []
    max_diff_list: List[float] = []

    for k in keys:
        s = single_records[k]
        b = batched_records[k]
        if str(s["text"]).strip() == str(b["text"]).strip():
            exact_matches += 1
        s_res = np.asarray(s["res_lfc"], dtype=np.float64)
        b_res = np.asarray(b["res_lfc"], dtype=np.float64)
        s_full = np.asarray(s["pred_lfc"], dtype=np.float64)
        b_full = np.asarray(b["pred_lfc"], dtype=np.float64)

        r_res_list.append(residual_pearson_r(s_res, b_res))
        r_full_list.append(residual_pearson_r(s_full, b_full))

        jac_list.append(jaccard_signed(s["up"], s["down"], b["up"], b["down"], k=100))
        flip_list.append(sign_flip_rate(s["up"], s["down"], b["up"], b["down"]))
        max_diff_list.append(float(np.max(np.abs(s_full - b_full))) if s_full.size else 0.0)

    exact_rate = float(exact_matches / len(keys))
    mean_r_res = float(np.mean(r_res_list))
    min_r_res = float(np.min(r_res_list))
    mean_r_full = float(np.mean(r_full_list))
    min_r_full = float(np.min(r_full_list))
    mean_jac = float(np.mean(jac_list))
    max_flip = float(np.max(flip_list))
    max_diff = float(np.max(max_diff_list))

    reasons: List[str] = []
    if mean_r_res < thresholds.min_mean_r_res:
        reasons.append(f"mean_r_res={mean_r_res:.5f} < {thresholds.min_mean_r_res}")
    if min_r_res < thresholds.min_worst_r_res:
        reasons.append(f"min_r_res={min_r_res:.5f} < {thresholds.min_worst_r_res}")
    if mean_r_full < thresholds.min_mean_r_full:
        reasons.append(f"mean_r_full={mean_r_full:.5f} < {thresholds.min_mean_r_full}")
    if max_flip > thresholds.max_sign_flip_pct:
        reasons.append(f"max_sign_flip_pct={max_flip:.3f}% > {thresholds.max_sign_flip_pct}%")
    if max_diff > thresholds.max_abs_lfc_diff:
        reasons.append(f"max_abs_lfc_diff={max_diff:.5f} > {thresholds.max_abs_lfc_diff}")

    return ParityGateResult(
        batch_size=int(batch_size),
        n_probes=len(keys),
        passed=(len(reasons) == 0),
        exact_text_match_rate=round(exact_rate, 4),
        mean_r_res=round(mean_r_res, 6),
        min_r_res=round(min_r_res, 6),
        mean_r_full=round(mean_r_full, 6),
        min_r_full=round(min_r_full, 6),
        mean_jac100=round(mean_jac, 4),
        max_sign_flip_pct=round(max_flip, 4),
        max_abs_lfc_diff=round(max_diff, 6),
        failed_reasons=reasons,
    )


def select_certified_batch_size(results: Sequence[ParityGateResult]) -> int:
    """패리티 게이트를 통과한 최대 배치 크기를 반환합니다(모두 실패 시 안전하게 1 반환)."""
    passing = [r.batch_size for r in results if r.passed and r.batch_size >= 1]
    return int(max(passing)) if passing else 1


def load_cellgemma_model_and_tokenizer(
    use_4bit: bool = False,
    model_id: str = MODEL_ID,
    revision: str = PINNED_COMMIT_SHA,
    attn_implementation: Optional[str] = None,
) -> Tuple[Any, Any]:
    """Colab/GPU 환경에서 커밋 고정 CellGemma 모델과 left-padding 토크나이저를 로드합니다.

    Gemma 4 FP16 로짓 오버플로(cudaErrorAssert) 방지를 위해 항상 `torch.bfloat16`을 강제합니다.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    extra_kwargs: Dict[str, Any] = {}
    if attn_implementation is not None:
        extra_kwargs["attn_implementation"] = attn_implementation

    if not use_4bit:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=revision,
            device_map="auto",
            dtype=torch.bfloat16,
            **extra_kwargs,
        ).eval()
        return model, tokenizer

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        device_map="auto",
        dtype=torch.bfloat16,
        quantization_config=bnb_config,
        **extra_kwargs,
    ).eval()
    return model, tokenizer


def resolve_eos_token_ids(tokenizer: Any) -> Tuple[List[int], Optional[int]]:
    """토크나이저에서 유효한 EOS/EOT(`'<turn|>'`) 토큰 ID와 PAD 토큰 ID를 안전하게 추출합니다.

    `<turn|>`이 어휘에 없어 `unk_token_id`를 반환하는 경우를 EOS 목록에서 배제합니다.
    """
    eos_id = getattr(tokenizer, "eos_token_id", None)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = eos_id

    eot_id = None
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        cand = tokenizer.convert_tokens_to_ids("<turn|>")
        if isinstance(cand, int) and cand >= 0 and cand != unk_id:
            eot_id = cand

    eos_ids: List[int] = []
    for tid in (eos_id, eot_id):
        if isinstance(tid, int) and tid not in eos_ids:
            eos_ids.append(tid)
    return eos_ids, pad_id


def trim_generated_token_ids(
    gen_ids: Sequence[int],
    eos_ids: Sequence[int],
    pad_id: Optional[int],
) -> List[int]:
    """배치 생성 출력에서 첫 EOS/EOT 또는 PAD 토큰 이후를 잘라낸 순수 생성 토큰 ID 목록을 반환합니다."""
    eos_set = set(eos_ids)
    trimmed: List[int] = []
    for tid in gen_ids:
        t_int = int(tid)
        if t_int in eos_set:
            break
        if pad_id is not None and t_int == pad_id:
            break
        trimmed.append(t_int)
    return trimmed


def run_batched_generation(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    do_sample: bool = False,
    temperature: float = 0.7,
    max_new_tokens: int = 2048,
    seed: int = 42,
) -> List[Tuple[List[int], str]]:
    """Left-padded 배치 추론을 실행하고 입력 순서를 보존해 `(생성 토큰 ID 목록, 디코딩 텍스트)`를 반환합니다."""
    import torch

    if not prompts:
        return []

    tokenizer.padding_side = "left"
    eos_ids, pad_id = resolve_eos_token_ids(tokenizer)
    target_device = getattr(model, "device", None)
    if target_device is None:
        target_device = next(model.parameters()).device

    wrapped = [wrap_gemma_chat_turn(p) for p in prompts]
    encoded = tokenizer(
        wrapped,
        return_tensors="pt",
        padding=True,
        add_special_tokens=False,
    ).to(target_device)

    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": int(max_new_tokens),
        "pad_token_id": pad_id,
        "eos_token_id": eos_ids,
    }
    if do_sample:
        gen_kwargs.update({"do_sample": True, "temperature": float(temperature)})
    else:
        gen_kwargs.update({"do_sample": False})

    with torch.no_grad():
        outputs = model.generate(**encoded, **gen_kwargs)

    input_len = int(encoded["input_ids"].shape[1])
    results: List[Tuple[List[int], str]] = []
    for row_idx in range(len(prompts)):
        gen_ids_raw = outputs[row_idx, input_len:].detach().cpu().tolist()
        trimmed = trim_generated_token_ids(gen_ids_raw, eos_ids=eos_ids, pad_id=pad_id)
        text = tokenizer.decode(trimmed, skip_special_tokens=True).strip()
        results.append((trimmed, text))
    return results


def group_jobs_by_prompt(
    jobs: Sequence[Mapping[str, Any]],
    prompt_key: str = "prompt",
    len_key: str = "tok_len",
) -> List[List[Mapping[str, Any]]]:
    """동일한 프롬프트 문자열을 가진 Greedy 작업을 하나의 그룹으로 묶어 중복 추론을 제거합니다.

    각 그룹 내부는 입력 순서를 보존하며, 그룹 목록은 `(토큰 길이, 프롬프트 해시)` 순으로 결정론적 정렬됩니다.
    """
    grouped: Dict[str, List[Mapping[str, Any]]] = {}
    for job in jobs:
        p_hash = sha256_text(str(job[prompt_key]))
        grouped.setdefault(p_hash, []).append(job)

    ordered_hashes = sorted(
        grouped.keys(),
        key=lambda h: (int(grouped[h][0].get(len_key, 0)), h),
    )
    return [grouped[h] for h in ordered_hashes]


def select_shard_items(
    items: Sequence[Any],
    shard_idx: int,
    num_shards: int,
) -> List[Any]:
    """아이템 목록을 인터리브(`i % num_shards == shard_idx`) 방식으로 균등 분할합니다.

    `shard_idx == -1`인 경우 병합·요약 전용 모드로 간주해 빈 리스트를 반환합니다.
    """
    n_shards = int(num_shards)
    s_idx = int(shard_idx)
    if n_shards < 1:
        raise ValueError(f"num_shards는 1 이상이어야 합니다(입력: {num_shards}).")
    if s_idx == -1:
        return []
    if n_shards == 1:
        if s_idx != 0:
            raise ValueError(f"num_shards=1일 때 shard_idx는 0 또는 -1이어야 합니다(입력: {shard_idx}).")
        return list(items)
    if s_idx < 0 or s_idx >= n_shards:
        raise ValueError(f"shard_idx는 [0, {n_shards - 1}] 또는 -1이어야 합니다(입력: {shard_idx}).")
    return [item for i, item in enumerate(items) if i % n_shards == s_idx]
