"""원자적(Atomic) JSONL 체크포인터, 자동 재개, SHA-256 봉인 유틸리티."""

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple
import numpy as np


def sanitize_json_value(obj: Any) -> Any:
    """NumPy 스칼라/배열과 NaN/Inf를 엄격한 RFC-8259 JSON 호환 파이썬 타입으로 변환합니다."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.ndarray):
        return [sanitize_json_value(x) for x in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_value(x) for x in obj]
    return obj


def sha256_file(path: os.PathLike | str) -> str:
    """파일의 SHA-256 16진수 해시를 계산합니다."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    """UTF-8 문자열의 SHA-256 16진수 해시를 계산합니다."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def atomic_write_json(path: os.PathLike | str, payload: Any, indent: int = 2) -> str:
    """임시 파일 기록 + fsync + 원자적 교체(os.replace)로 JSON을 안전 저장합니다."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(sanitize_json_value(payload), f, ensure_ascii=False, indent=indent, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            try:
                os.remove(tmp_name)
            except OSError:
                pass
        raise
    return sha256_file(target)


def write_sha256_manifest(
    base_dir: os.PathLike | str,
    rel_paths: Iterable[str],
    out_path: os.PathLike | str,
) -> Dict[str, str]:
    """지정된 상대 경로 목록의 SHA-256 체크섬 매니페스트(sha256sum 호환 형식)를 생성합니다."""
    base = Path(base_dir)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    hashes: Dict[str, str] = {}
    lines: List[str] = []
    for rel in sorted(set(rel_paths)):
        norm_rel = rel.replace("\\", "/")
        full_path = base / norm_rel
        if not full_path.is_file():
            raise FileNotFoundError(f"SHA-256 대상 파일이 존재하지 않습니다: {full_path}")
        digest = sha256_file(full_path)
        hashes[norm_rel] = digest
        lines.append(f"{digest}  {norm_rel}\n")

    fd, tmp_name = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".tmp", dir=str(out.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(lines)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, out)
    except Exception:
        if os.path.exists(tmp_name):
            try:
                os.remove(tmp_name)
            except OSError:
                pass
        raise
    return hashes


def verify_sha256_manifest(
    base_dir: os.PathLike | str,
    manifest_path: os.PathLike | str,
) -> Tuple[int, List[str]]:
    """SHA256SUMS 형식 매니페스트를 검증하고 (검사 수, 불일치/누락 목록)을 반환합니다."""
    base = Path(base_dir)
    failures: List[str] = []
    checked = 0
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            parts = line.split("  ", 1)
            if len(parts) != 2:
                failures.append(f"Line {line_no}: 잘못된 SHA256SUMS 형식")
                continue
            expected, rel = parts
            target = base / rel
            checked += 1
            if not target.is_file():
                failures.append(f"Missing: {rel}")
                continue
            actual = sha256_file(target)
            if actual != expected:
                failures.append(f"Mismatch: {rel} (expected {expected[:12]}, got {actual[:12]})")
    return checked, failures


class AtomicJSONLCheckpointer:
    """Google Drive FUSE 환경에서도 중단 복구가 보장되는 원자적 JSONL 체크포인터.

    - 매 레코드(또는 배치) 기록 후 즉시 `flush()` + `os.fsync()` 호출
    - 재개 시 반쪽만 써진 손상 라인은 예외로 중단하지 않고 자동 격리 카운트 후 복구
    - 동일한 `run_key`가 중복 존재하면 가장 마지막 유효 레코드를 채택
    """

    def __init__(self, path: os.PathLike | str, key_field: str = "run_key") -> None:
        self.path = Path(path)
        self.key_field = key_field
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.corrupt_line_count: int = 0

    def load_completed(self) -> Dict[str, Dict[str, Any]]:
        """기존 JSONL에서 완료된 유효 레코드를 `{run_key: record}` 형태로 로드합니다."""
        completed: Dict[str, Dict[str, Any]] = {}
        self.corrupt_line_count = 0
        if not self.path.exists():
            return completed

        with open(self.path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    self.corrupt_line_count += 1
                    continue
                if not isinstance(rec, dict) or self.key_field not in rec:
                    self.corrupt_line_count += 1
                    continue
                completed[str(rec[self.key_field])] = rec
        return completed

    def append_record(self, record: Mapping[str, Any]) -> None:
        """단일 레코드를 JSONL 끝에 기록하고 fsync로 디스크 반영을 보장합니다."""
        if self.key_field not in record:
            raise KeyError(f"레코드에 필수 키 '{self.key_field}'가 없습니다.")
        line = json.dumps(sanitize_json_value(dict(record)), ensure_ascii=False, allow_nan=False) + "\n"
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())

    def append_many(self, records: Iterable[Mapping[str, Any]]) -> int:
        """여러 레코드를 한 번에 안전 기록하고 기록 건수를 반환합니다."""
        buf: List[str] = []
        for rec in records:
            if self.key_field not in rec:
                raise KeyError(f"레코드에 필수 키 '{self.key_field}'가 없습니다.")
            buf.append(json.dumps(sanitize_json_value(dict(rec)), ensure_ascii=False, allow_nan=False) + "\n")
        if not buf:
            return 0
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:
            f.writelines(buf)
            f.flush()
            os.fsync(f.fileno())
        return len(buf)

    def compact(self) -> int:
        """손상 라인과 중복 키를 제거한 깨끗한 JSONL로 원자적 압축 저장합니다."""
        completed = self.load_completed()
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{self.path.name}.", suffix=".tmp", dir=str(self.path.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
                for rec in completed.values():
                    f.write(json.dumps(sanitize_json_value(rec), ensure_ascii=False, allow_nan=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, self.path)
        except Exception:
            if os.path.exists(tmp_name):
                try:
                    os.remove(tmp_name)
                except OSError:
                    pass
            raise
        self.corrupt_line_count = 0
        return len(completed)


def get_shard_jsonl_path(
    main_path: os.PathLike | str,
    shard_idx: int,
    num_shards: int,
) -> Path:
    """병렬 샤드 작업용 독립 JSONL 경로를 반환합니다(Drive FUSE 동시 쓰기 충돌 방지)."""
    n_shards = int(num_shards)
    s_idx = int(shard_idx)
    if n_shards < 1:
        raise ValueError(f"num_shards는 1 이상이어야 합니다(입력: {num_shards}).")
    base = Path(main_path)
    if n_shards == 1:
        return base
    if s_idx < 0 or s_idx >= n_shards:
        raise ValueError(f"shard_idx는 [0, {n_shards - 1}] 범위여야 합니다(입력: {shard_idx}).")
    return base.parent / "shards" / f"{base.stem}.shard{s_idx}of{n_shards}.jsonl"


def load_completed_with_shards(
    main_path: os.PathLike | str,
    key_field: str = "run_key",
) -> Tuple[Dict[str, Dict[str, Any]], int]:
    """메인 JSONL과 `shards/` 하위 샤드 JSONL들을 읽기 전용으로 통합 로드합니다."""
    base = Path(main_path)
    merged: Dict[str, Dict[str, Any]] = {}
    total_corrupt = 0

    cp_main = AtomicJSONLCheckpointer(base, key_field=key_field)
    merged.update(cp_main.load_completed())
    total_corrupt += cp_main.corrupt_line_count

    shards_dir = base.parent / "shards"
    if shards_dir.is_dir():
        for shard_file in sorted(shards_dir.glob(f"{base.stem}.shard*.jsonl")):
            cp_shard = AtomicJSONLCheckpointer(shard_file, key_field=key_field)
            merged.update(cp_shard.load_completed())
            total_corrupt += cp_shard.corrupt_line_count

    return merged, total_corrupt


def merge_shards_into_main(
    main_path: os.PathLike | str,
    key_field: str = "run_key",
) -> int:
    """메인 JSONL과 모든 샤드 JSONL을 병합해 결정론적 순서로 메인 파일에 원자적 기록합니다.

    동시 접근 안전성 및 감사 추적을 위해 `shards/` 원본 파일은 삭제하지 않고 보존합니다.
    """
    base = Path(main_path)
    base.parent.mkdir(parents=True, exist_ok=True)
    merged, _ = load_completed_with_shards(base, key_field=key_field)

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{base.name}.", suffix=".tmp", dir=str(base.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            for key in sorted(merged.keys()):
                rec = merged[key]
                f.write(json.dumps(sanitize_json_value(rec), ensure_ascii=False, allow_nan=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, base)
    except Exception:
        if os.path.exists(tmp_name):
            try:
                os.remove(tmp_name)
            except OSError:
                pass
        raise
    return len(merged)
