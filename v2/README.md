# AuditCell V2

`google/cellgemma-e4b`(공식 커밋 `6212145e0131d3744171739ea5232afc6aaa7c76`)를 대상으로 Tahoe-100M A549(`ACH-000681`) 습식 참조 비교(세포주 미상 입력 10개 평균 vs 농도 매칭 A549 참조, Unclipped/Clipped 기준선 및 희소성 감사), 30종 약물 SMILES 표기 비불변성 및 약물 단위 편집 거리 연관 분석(전체 300행 + 고유 278행 + 방향족 19종/비방향족 11종 층화), `n=100` 공식 `bfloat16` (`max_new_tokens=2048` 상한) 고정 프롬프트 사례 연구, Stage 2 `clamp_sign=True` 민감도표, K562 CRISPR 내부 프롬프트 민감도 감사(Replogle 습식 정답 미포함), Fail-Closed 패리티 게이트(`certified_batch_size=1` + 봉인 기록 내 독립 중복 60쌍[Exp 2 58쌍(고유 42개 약물·세포·문자열 조합) + DMSO 2쌍 = 총 고유 44조합] 디코딩 텍스트 100% 일치) 및 24-파일 SHA-256 봉인을 수행하는 V2 파이프라인입니다.

> 기존 V1 루트 파일(`SHA256SUMS.txt` 20/20)은 일절 변경하지 않으며, 모든 V2 자산은 `v2/` 하위에 독립 관리됩니다.
>
> **오프라인 검증기(`verify_auditcell_v2.py --mode full`) 보증 범위 구분:**
> - **오프라인 독립 재계산:** 24-파일 SHA-256(아티팩트 16 + 그림 8), 13개 노트북 AST 및 `_EMBEDDED_SOURCES` 실제 바이트 해시, JSONL 무손상/무중복, 패리티 게이트 스키마, Exp 1-4 비디코더 통계(`exp1` 대응 비교·희소성·`clamp_false`, `exp2` 약물 단위 전체 300행·고유 278행·방향족 층화, `exp3a` `clamp_false` Wilcoxon/BH-FDR·B2M 발화율·2048 상한 도달률, `exp3b` K562 평균, `exp4` NF4 요약) 및 봉인 기록 내 `bs=1` 60쌍 결정성 재집계.
> - **디코더 가중치 기반 봉인 산출물(스키마·교차 정합성 검증):** Stage 2 `model.safetensors` 가중치 실행이 필요한 `clamp_true` 민감도 수치와 `decoder_crosscheck_audit`(Exp 1 310행 불일치 0건, Exp 3A 660행 최대 절대오차 `7.99e-7`, Exp 2 stochastic 90행, Exp 1 vs Exp 3A Celecoxib 비교)는 NB4 실행 시 핀된 디코더로 생성·봉인되며, 오프라인 CLI는 그 스키마·허용오차·파일 간 교차 정합성 및 SHA-256 무결성을 검증합니다.
> - **`bs=1` 60/60 결정성 참고:** 봉인 기록 내 60쌍(Exp 2 NoStereo 42쌍 + Kekulé 16쌍[앞의 58쌍이 기준 출력을 공유해 Exp 2 고유 약물·세포·문자열 조합 42개] + Exp 1 vs Exp 2 DMSO 2쌍 = 총 고유 44조합)의 디코딩 텍스트 완전 일치 실측치입니다. 현재 배포된 NB1을 처음부터 재실행할 때는 동일 SMILES 문자열에 대해 1회 추론 후 복제(`dedup_source_run_key`) 경로가 적용되어 GPU 비용을 절감하며, `audit_bs1_determinism()`은 복제 행을 자동 제외합니다.

## 폴더 구조

```text
v2/
├── DESIGN_V2.md                     # 전체 V2 실험 설계서, CU 예산, 실행 순서
├── README.md                        # 현재 문서
├── auditcell_v2/                    # 핵심 Python 패키지 (CPU 테스트 가능 + 지연 GPU 어댑터)
│   ├── config.py                    # 고정 상수, 약물·경로 정의, 패리티 임계값
│   ├── prompts.py                   # CellGemma 프롬프트 생성 및 유전자 파싱
│   ├── decoder.py                   # Stage 2 ExpressionDecoder (NumPy 참조 + PyTorch 어댑터 + 부호 감사)
│   ├── metrics.py                   # Pearson/Spearman/Cosine/Signed Jaccard/Sign-Flip/방향 정확도
│   ├── smiles_audit.py              # 7종 SMILES 변형 생성, BPE·문자 편집 거리, 중복 제거·방향족 층화 연관 분석
│   ├── ground_truth.py              # Tahoe-100M A549 습식 참조 정렬, 5대+Clipped 기준선, clamp_sign 요약
│   ├── stats.py                     # 대응표본 Wilcoxon, 10,000 부트스트랩 CI, Cohen's dz, BH-FDR, clamp_sign 민감도표
│   ├── checkpoint.py                # 원자적 JSONL 체크포인터, 자동 재개, SHA-256 도구
│   ├── inference.py                 # 길이 버킷 Left-Padded 배치 추론 및 패리티 게이트
│   └── verifier.py                  # Fail-Closed V2 검증 핵심 모듈 (13개 노트북 실제 바이트 해시 + 24-파일 전수 재계산)
├── verify_auditcell_v2.py           # V2 검증 CLI (--mode code|manifest|full, 기본 --min-cells 100)
├── build_notebooks.py               # auditcell_v2 소스에서 턴키 Colab 노트북 13종 생성·동기화
├── notebooks/                       # Google Colab 실행용 턴키 노트북 13종 (NB0-NB4 5종 + shards/ 8종)
└── tests/                           # 로컬 CPU 단위 테스트 (pytest)
```

## 빠른 검증 (로컬 CPU)

```bash
# 1. V1 무결성 확인 (20/20 유지)
python verify_auditcell.py

# 2. V2 단위 테스트 실행
python -m pytest v2/tests -p no:cacheprovider -v

# 3. V2 코드·노트북(13종) 정합성 검증
python v2/verify_auditcell_v2.py --mode code

# 4. V2 전체 봉인 결과(24-파일, n=100) Fail-Closed 검증
python v2/verify_auditcell_v2.py --mode full --artifacts-dir v2/artifacts --min-cells 100
```

## Google Colab 실행 순서

자세한 배경과 예산 추정은 [DESIGN_V2.md](DESIGN_V2.md)를 참고하세요.

1. `v2/notebooks/v2_nb0_build_manifest_and_ground_truth.ipynb` (CPU, 약 3-5분, 0 CU)
2. `v2/notebooks/v2_nb1_parity_gate_and_smiles_audit.ipynb` (L4/A100, 약 20-60분, 약 5-8 CU)
3. `v2/notebooks/v2_nb2_ground_truth_and_quantization_benchmark.ipynb` (L4/A100, 약 15-45분, 약 4-5 CU)
4. `v2/notebooks/v2_nb3_n100_repurposing_and_k562_crispr.ipynb` (A100 권장, 약 45-60분, 약 10-15 CU)
5. `v2/notebooks/v2_nb4_analysis_figures_and_verify.ipynb` (CPU, 약 2-3분, 0 CU)
