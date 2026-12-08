"""원자적 JSONL 체크포인터, SHA-256 봉인, 길이 버킷팅, Batch-vs-Single 패리티 게이트 테스트."""

from pathlib import Path
import sys
import numpy as np
import pytest

V2_ROOT = Path(__file__).resolve().parents[1]
if str(V2_ROOT) not in sys.path:
    sys.path.insert(0, str(V2_ROOT))

from auditcell_v2.checkpoint import (  # noqa: E402
    AtomicJSONLCheckpointer,
    atomic_write_json,
    get_shard_jsonl_path,
    load_completed_with_shards,
    merge_shards_into_main,
    sanitize_json_value,
    verify_sha256_manifest,
    write_sha256_manifest,
)
from auditcell_v2.config import ParityThresholds  # noqa: E402
from auditcell_v2.inference import (  # noqa: E402
    evaluate_parity_records,
    group_jobs_by_prompt,
    plan_length_buckets,
    resolve_eos_token_ids,
    select_certified_batch_size,
    select_shard_items,
    trim_generated_token_ids,
)


def test_atomic_jsonl_checkpointer_resume_corrupt_recovery_and_compact(tmp_path: Path):
    jsonl_path = tmp_path / "run.jsonl"
    cp = AtomicJSONLCheckpointer(jsonl_path)
    assert cp.load_completed() == {}

    cp.append_record({"run_key": "k1", "val": 1})
    cp.append_many([{"run_key": "k2", "val": 2}, {"run_key": "k1", "val": 10}])

    # 중단 사고 시 반쪽짜리 손상 JSON 라인 시뮬레이션
    with open(jsonl_path, "a", encoding="utf-8") as f:
        f.write('{"run_key": "k3", "val": 999\n')
        f.write('{"missing_key": 1}\n')

    loaded = cp.load_completed()
    assert cp.corrupt_line_count == 2
    assert set(loaded.keys()) == {"k1", "k2"}
    assert loaded["k1"]["val"] == 10  # 마지막 유효 레코드 우선

    n_clean = cp.compact()
    assert n_clean == 2
    reloaded = cp.load_completed()
    assert cp.corrupt_line_count == 0
    assert reloaded == loaded

    with pytest.raises(KeyError):
        cp.append_record({"no_run_key": 123})


def test_atomic_write_and_sha256_manifest_tamper_detection(tmp_path: Path):
    f1 = tmp_path / "a.json"
    f2 = tmp_path / "sub" / "b.json"
    atomic_write_json(f1, {"x": 1})
    atomic_write_json(f2, {"y": [1, 2, 3]})

    sums = tmp_path / "SHA256SUMS_V2.txt"
    write_sha256_manifest(tmp_path, ["a.json", "sub/b.json"], sums)
    checked, fails = verify_sha256_manifest(tmp_path, sums)
    assert checked == 2 and fails == []

    # 1바이트 변조 시 즉시 탐지
    f1.write_text('{"x": 2}\n', encoding="utf-8")
    checked2, fails2 = verify_sha256_manifest(tmp_path, sums)
    assert checked2 == 2 and len(fails2) == 1 and "Mismatch" in fails2[0]


def test_plan_length_buckets_preserves_all_items_deterministically():
    items = ["p0", "p1", "p2", "p3", "p4"]
    lens = [300, 100, 250, 100, 500]
    buckets = plan_length_buckets(items, lens, batch_size=2)
    assert len(buckets) == 3
    # 첫 버킷은 가장 짧은 길이(100, 100)인 p1, p3이어야 함
    assert [it for _, it in buckets[0]] == ["p1", "p3"]
    flat_idxs = sorted(idx for b in buckets for idx, _ in b)
    assert flat_idxs == [0, 1, 2, 3, 4]
    assert plan_length_buckets([], [], batch_size=4) == []
    with pytest.raises(ValueError):
        plan_length_buckets(items, lens, batch_size=0)


def test_parity_gate_pass_fail_and_fallback_selection():
    vec1 = np.array([0.5, -0.3, 0.2, 0.0, -0.1])
    vec2 = np.array([0.1, 0.4, -0.6, 0.0, 0.2])
    single = {
        "p0": {"text": "+G0 -G1", "res_lfc": vec1, "pred_lfc": vec1, "up": ["G0"], "down": ["G1"]},
        "p1": {"text": "+G1 -G2", "res_lfc": vec2, "pred_lfc": vec2, "up": ["G1"], "down": ["G2"]},
    }
    # bs=4: 완전 일치 -> PASS
    res_bs4 = evaluate_parity_records(single, single, batch_size=4, thresholds=ParityThresholds())
    assert res_bs4.passed is True
    assert res_bs4.exact_text_match_rate == 1.0
    assert res_bs4.mean_r_res == 1.0

    # bs=8: 부호 반전 + 오차 초과 -> FAIL
    bad_bs8 = {
        "p0": {"text": "-G0 +G1", "res_lfc": -vec1, "pred_lfc": -vec1, "up": ["G1"], "down": ["G0"]},
        "p1": single["p1"],
    }
    res_bs8 = evaluate_parity_records(single, bad_bs8, batch_size=8, thresholds=ParityThresholds())
    assert res_bs8.passed is False
    assert len(res_bs8.failed_reasons) >= 2

    # 인증 배치 크기 선택: bs=4 통과, bs=8 실패 -> 4 선택; 모두 실패 -> 1 폴백
    assert select_certified_batch_size([res_bs4, res_bs8]) == 4
    assert select_certified_batch_size([res_bs8]) == 1


def test_json_sanitization_strict_rfc8259_and_eos_trimming(tmp_path: Path):
    payload = {
        "a": np.float32(1.5),
        "b": np.int64(7),
        "c": np.bool_(True),
        "nan_val": float("nan"),
        "inf_val": float("inf"),
        "arr": np.array([1.0, np.nan]),
    }
    p = tmp_path / "strict.json"
    atomic_write_json(p, payload)
    raw = p.read_text(encoding="utf-8")
    assert "NaN" not in raw and "Infinity" not in raw
    sanitized = sanitize_json_value(payload)
    assert sanitized["nan_val"] is None and sanitized["inf_val"] is None and sanitized["arr"] == [1.0, None]

    # <turn|>가 unk_token_id를 반환하는 토크나이저에서는 EOS 목록에 포함되면 안 됨
    class DummyTokMissingEot:
        eos_token_id = 1
        pad_token_id = 0
        unk_token_id = 3

        def convert_tokens_to_ids(self, tok: str):
            return 3 if tok == "<turn|>" else 99

    eos_ids, pad_id = resolve_eos_token_ids(DummyTokMissingEot())
    assert eos_ids == [1] and pad_id == 0

    class DummyTokWithEot:
        eos_token_id = 1
        pad_token_id = 0
        unk_token_id = 3

        def convert_tokens_to_ids(self, tok: str):
            return 106 if tok == "<turn|>" else 3

    eos_ids2, pad_id2 = resolve_eos_token_ids(DummyTokWithEot())
    assert eos_ids2 == [1, 106] and pad_id2 == 0
    assert trim_generated_token_ids([10, 20, 106, 30, 0], eos_ids2, pad_id2) == [10, 20]
    assert trim_generated_token_ids([10, 0, 20], eos_ids2, pad_id2) == [10]


def test_shard_paths_merge_and_corrupt_isolation(tmp_path: Path):
    main_path = tmp_path / "exp2_smiles_audit.jsonl"
    assert get_shard_jsonl_path(main_path, 0, 1) == main_path
    s0_path = get_shard_jsonl_path(main_path, 0, 4)
    s1_path = get_shard_jsonl_path(main_path, 1, 4)
    assert s0_path == tmp_path / "shards" / "exp2_smiles_audit.shard0of4.jsonl"
    assert s1_path == tmp_path / "shards" / "exp2_smiles_audit.shard1of4.jsonl"

    with pytest.raises(ValueError):
        get_shard_jsonl_path(main_path, 0, 0)
    with pytest.raises(ValueError):
        get_shard_jsonl_path(main_path, 4, 4)

    cp_main = AtomicJSONLCheckpointer(main_path)
    cp_main.append_record({"run_key": "k0", "v": 1})
    cp_s0 = AtomicJSONLCheckpointer(s0_path)
    cp_s0.append_record({"run_key": "k1", "v": 2})
    cp_s1 = AtomicJSONLCheckpointer(s1_path)
    cp_s1.append_record({"run_key": "k0", "v": 99})
    cp_s1.append_record({"run_key": "k2", "v": 3})
    with open(s1_path, "a", encoding="utf-8") as f:
        f.write('{"run_key": "broken"\n')

    merged, corrupt_cnt = load_completed_with_shards(main_path)
    assert corrupt_cnt == 1
    assert set(merged.keys()) == {"k0", "k1", "k2"}
    assert merged["k0"]["v"] == 99  # 샤드 최신 레코드 반영

    n_merged = merge_shards_into_main(main_path)
    assert n_merged == 3
    assert s0_path.is_file() and s1_path.is_file()  # 원본 샤드 파일 보존

    reloaded_main = AtomicJSONLCheckpointer(main_path).load_completed()
    assert set(reloaded_main.keys()) == {"k0", "k1", "k2"}
    assert reloaded_main["k0"]["v"] == 99


def test_group_jobs_by_prompt_and_select_shard_items():
    jobs = [
        {"run_key": "A1", "prompt": "PROMPT_LONG", "tok_len": 300},
        {"run_key": "B1", "prompt": "PROMPT_SHORT", "tok_len": 100},
        {"run_key": "A2", "prompt": "PROMPT_LONG", "tok_len": 300},
        {"run_key": "C1", "prompt": "PROMPT_MID", "tok_len": 200},
        {"run_key": "A3", "prompt": "PROMPT_LONG", "tok_len": 300},
    ]
    groups = group_jobs_by_prompt(jobs)
    assert len(groups) == 3
    # 길이순 정렬: SHORT(100) -> MID(200) -> LONG(300)
    assert [g[0]["tok_len"] for g in groups] == [100, 200, 300]
    assert [j["run_key"] for j in groups[2]] == ["A1", "A2", "A3"]

    items = list(range(10))
    shards = [select_shard_items(items, s, 4) for s in range(4)]
    combined = [x for sh in shards for x in sh]
    assert sorted(combined) == items
    assert len(combined) == len(set(combined))
    assert select_shard_items(items, -1, 4) == []
    assert select_shard_items(items, 0, 1) == items
    with pytest.raises(ValueError):
        select_shard_items(items, 1, 1)
    with pytest.raises(ValueError):
        select_shard_items(items, 4, 4)
