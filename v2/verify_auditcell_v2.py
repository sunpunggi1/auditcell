#!/usr/bin/env python3
"""AuditCell V2 Fail-Closed 정합성·매니페스트·통계 검증 CLI.

사용 예시:
  python v2/verify_auditcell_v2.py --mode code
  python v2/verify_auditcell_v2.py --mode manifest --artifacts-dir /path/to/artifacts
  python v2/verify_auditcell_v2.py --mode full --artifacts-dir /path/to/artifacts
"""

import argparse
from pathlib import Path
import sys

V2_ROOT = Path(__file__).resolve().parent
REPO_ROOT = V2_ROOT.parent
if str(V2_ROOT) not in sys.path:
    sys.path.insert(0, str(V2_ROOT))

from auditcell_v2.verifier import (  # noqa: E402
    verify_v1_untouched,
    verify_v2_code_and_notebooks,
    verify_v2_full_results,
    verify_v2_manifest,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AuditCell V2 Fail-Closed 검증기")
    parser.add_argument(
        "--mode",
        choices=("code", "manifest", "full"),
        default="code",
        help="검증 단계 선택: code(코드·노트북·V1 불변), manifest(NB0 매니페스트), full(24-파일 SHA256·비디코더 통계/clamp_false 독립 재계산·디코더 봉인 산출물 스키마/교차 정합성)",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=V2_ROOT / "artifacts",
        help="NB0-NB4 결과물 폴더 경로",
    )
    parser.add_argument(
        "--min-cells",
        type=int,
        default=100,
        help="full 모드에서 요구하는 최소 재창출 세포 수 (기본 100)",
    )
    parser.add_argument(
        "--skip-v1-check",
        action="store_true",
        help="Colab 단독 폴더처럼 V1 루트가 없는 환경에서 V1 체크를 생략합니다.",
    )
    args = parser.parse_args(argv)

    all_ok = True

    if not args.skip_v1_check:
        v1_ok, v1_msg = verify_v1_untouched(REPO_ROOT)
        print(f"[{'PASS' if v1_ok else 'FAIL'}] {v1_msg}")
        all_ok = all_ok and v1_ok

    if args.mode == "code" or (args.mode == "full" and (V2_ROOT / "notebooks").is_dir()):
        code_ok, code_errs = verify_v2_code_and_notebooks(V2_ROOT)
        if code_ok:
            print("[PASS] V2 패키지 구문, DESIGN_V2.md/README.md, 턴키 노트북 AST 및 모듈 동기화 해시 일치 (0 failures).")
        else:
            all_ok = False
            print(f"[FAIL] V2 코드/노트북 검증 실패 ({len(code_errs)}건):")
            for err in code_errs:
                print(f"  - {err}")

    if args.mode in ("manifest", "full"):
        man_ok, man_errs = verify_v2_manifest(args.artifacts_dir / "v2_experiment_manifest.json")
        if man_ok:
            print("[PASS] v2_experiment_manifest.json 스키마·약물 7변형·K562 표적 검증 통과.")
        else:
            all_ok = False
            print(f"[FAIL] 매니페스트 검증 실패 ({len(man_errs)}건):")
            for err in man_errs:
                print(f"  - {err}")

    if args.mode == "full":
        full_ok, full_errs = verify_v2_full_results(
            args.artifacts_dir,
            min_repurposing_cells=args.min_cells,
            strict_complete=True,
        )
        if full_ok:
            print(
                "[PASS] V2 오프라인 검증 통과 (0 failures): "
                "독립 재계산[24-파일 SHA-256(아티팩트 16 + 그림 8), 행 수, 패리티 게이트, Exp 1-4 비디코더 통계 및 clamp_false 재계산] "
                "+ 디코더 기반 봉인 산출물[clamp_true, decoder_crosscheck_audit 스키마·교차 정합성] 확인 완료."
            )
        else:
            all_ok = False
            print(f"[FAIL] V2 전체 결과 검증 실패 ({len(full_errs)}건):")
            for err in full_errs:
                print(f"  - {err}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
