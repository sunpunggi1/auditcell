# AuditCell V2 실험 설계서 (Architecture & Execution Plan)

> **대상 모델**: `google/cellgemma-e4b` (Hugging Face 공식 커밋 고정: `6212145e0131d3744171739ea5232afc6aaa7c76`)  
> **V1 저장소 불변성 원칙**: 기존 V1 아티팩트(`SHA256SUMS.txt` 20/20 파일)는 단 1바이트도 수정하지 않으며, 모든 V2 설계서·코드·노트북·테스트·결과물은 `v2/` 하위에 독립 구축합니다.  
> **가용 연산 예산**: Google Colab **940 Compute Units(CU)** (NVIDIA L4 24GB / A100 40GB-80GB 활용 가능)

---

## 1. V2 목표 및 V1 한계점의 근본 해결

AuditCell V1(166회 GPU 추론, 13개 Stage 2 디코더 전수 감사)은 CellGemma의 5대 취약점(Stage 2 절단 결합 왜곡, Null-Perturbation 비역전, SMILES 우위 및 표기 비불변성, 4-bit NF4 정밀도 벤치마크, `n=10` 보정 약물 재창출)을 최초 규명했습니다. 그러나 최고 수준의 동료심사(예: *Nature Methods* / *Nature Machine Intelligence* / *bioRxiv* V2) 관점에서 다음 네 가지 구조적 한계가 남아 있었습니다.

| V1의 핵심 한계 | V2의 근본 해결 전략 | 기대 학술적 도약 |
| :--- | :--- | :--- |
| **1. 외부 습식(Wet-lab) 정답 부재** | `tahoebio/Tahoe-100M` A549(`ACH-000681`) 14-plate 사전계산 `pseudobulk_differential_expression` 참조 대조 + 5대 기준선(`Zero`, `Mean_Delta_Global` Unclipped/Clipped, `Raw`, `Residual`, `VehicleCal`) 정면 비교 | "모델 내부 일관성 감사"에서 **"외부 습식 참조 전사체 정확도 + 단순 기준선 대비 효용성·희소성 검증"**(*Nature Methods* 2025 기준 충족)으로 격상 |
| **2. 소규모 SMILES 감사(5종) 및 원인 미규명** | **30종 화학적 다양성 약물 x 7종 표기 변형**(`Tahoe_Orig`, `RDKit_Arom`, `PubChem_Kek`, `NoStereo`, `Rand1-3`) + **Gemma BPE·문자 편집 거리 약물 단위 연관 분석**(전체 300행 + 고유 278행 + 방향족 19종/비방향족 11종 층화) | 학습 코퍼스 원문 표기(`Tahoe_Orig`) 대비 표기 붕괴 규모와 **편집 거리-예측 불일치 간 정량적 연관성 근거(관측적 분석, 비인과)** 확보 |
| **3. `n=10`·4-bit·1024토큰 기반 재창출 검증** | `controls_sample.json` 전체 코호트(**`n=100` 세포**, 세포주 메타데이터 부재로 고정 프롬프트 사례 연구)를 **공식 `bfloat16` + `max_new_tokens=2048` 상한**(전 6개 JSONL 상한 도달률 투명 계측) 및 Stage 2 `clamp_sign=True` 민감도표로 재검증 | V1의 3대 방법론적 지적(표본 크기·양자화·토큰 상한 및 Stage 2 부호 반전 산물)을 투명하게 정량화 |
| **4. 단건 추론(배치=1) 및 중단 복구 취약** | **길이 버킷팅 Left-Padded 배치 추론** + **Fail-Closed Batch-vs-Single 패리티 게이트**(실측 결과 L4에서 `bs=2, 4` 미달로 `certified_batch_size=1` 자동 폴백 + 독립 중복 60쌍 100% 바이트 결정성 확인) + 원자적 JSONL 체크포인트 | 패딩 수치 오차 원천 차단, 100% 바이트 결정성 보증, Colab 런타임 끊김 시 0% 손실 자동 복구 |

---

## 2. 초기 제안 대비 V2 핵심 업그레이드 사항

단순히 V1 실험 규모만 늘리지 않고, 아래와 같이 **방법론적 결함을 선제 차단하는 6가지 아키텍처 업그레이드**를 반영했습니다.

1. **Fail-Closed Batch-vs-Single 패리티 게이트 (`NB1` 최우선 실행)**
   - Decoder-only LLM(특히 Gemma 계열 + SDPA/FlashAttention)에서 `padding_side="left"` 배치 추론은 `attention_mask` 처리나 `bf16` 행렬곱 누적 순서 차이로 `batch_size=1`과 미세하게 달라질 수 있습니다.
   - V2는 본격 실험 전에 8개 가변 길이 프롬프트로 `batch_size=1` vs `2` vs `4` vs `8`을 대조하고, **`mean_r_res >= 0.995`, `min_r_res >= 0.985`, `max_sign_flip <= 0.5%`, `max_abs_lfc_diff <= 0.02`**를 모두 통과한 최대 배치 크기만 자동 인증합니다(미달하거나 상위 배치에서 CUDA OOM이 발생하면 캐시를 해제하고 하위 통과 배치 또는 `batch_size=1`로 자동 폴백).
2. **`Tahoe_Orig` 원문 표기 분리 및 `NoStereo` 엄격 구별**
   - V1에서는 비방향족 약물(Simvastatin)에서 Kekulé 자리에 `NoStereo`를 대체 배치했으나, V2에서는 7종 변형을 엄격히 분리합니다.
     - **동일 입체이성질체 군(Exact Isomer)**: `Tahoe_Orig`, `RDKit_Arom`, `PubChem_Kek`, `Rand1`, `Rand2`, `Rand3` (RDKit 정규화 왕복 일치 + 가능 시 InChIKey 일치 강제 검증)
     - **입체화학 제거 절제 군(Stereochem Ablation)**: `NoStereo` (`isomericSmiles=False`, 입체중심이 있는 약물만 별도 집계)
   - 이를 통해 "학습 데이터 원문(`Tahoe_Orig`)이 RDKit aromatic인지 PubChem Kekulé인지"와 "실제 Tahoe-100M 습식 LFC 정확도가 어느 표기에서 최고인지"를 직접 판정합니다.
3. **BPE·문자 편집 거리 연관 분석(Observational Association Modeling)**
   - 단순 상관관계 저하 보고를 넘어, CellGemma 실제 토크나이저로 각 SMILES를 인코딩해 다음 지표를 산출합니다.
     - 정규화 BPE 토큰 Levenshtein 거리 (`bpe_norm_lev`)
     - BPE 토큰 멀티셋 Jaccard 거리 (`bpe_multiset_jaccard`)
     - 문자 단위 Levenshtein 거리 (`char_norm_lev`) 및 토큰 길이 변화율 (`tok_len_delta_ratio`)
   - **입체화학 혼입 및 유사반복 차단**: 1차 편집 거리 연관 분석은 화학적으로 100% 동일한 입체이성질체(`exact_isomer` 군)만 분리하고 약물 단위(`n=30` 약물 평균, 10,000회 순열 p 및 부트스트랩 95% CI)로 집계합니다. 또한 비방향족 11종 약물에서 `PubChem_Kek == RDKit_Arom` 중복을 제거한 고유 278행 민감도 분석과 방향족 19종/비방향족 11종 층화 요약을 병행합니다(편집 거리와 예측 불일치 간 관측적 연관성을 정량 보고하며, 토크나이저 단독 인과 주장으로 과장하지 않습니다).
4. **습식 정답 대조 시 `ln` vs `log2` 스케일 불변 평가 및 5대 기준선 정면 비교**
   - CellGemma의 `controls_sample.json`은 `log1p` 공간(자연로그 계열)이고 DESeq2/Tahoe pseudobulk `log2FoldChange`는 밑이 2인 로그 공간입니다.
   - 따라서 V2는 양의 상수 배율에 완전히 불변인 **Pearson $r$, Spearman $\rho$, Cosine 유사도, 방향 일치율(Sign Accuracy %), Top-K DEG 부호 일치 Jaccard**를 1차 지표로 사용하고, `z-score` 표준화 RMSE를 보조 지표로 보고합니다.
   - 모든 약물·유전자에서 **5대 기준선**(`Zero_Change`, `Mean_Delta_Global`, `CellGemma_Raw`, `CellGemma_Residual`, `CellGemma_VehicleCal`)을 동일 유전자 집합(전체 공통 유전자, 유의 DEG `padj < 0.05`, Top-50/100 `|log2FC|`)에서 정면 비교합니다.
5. **Stage 2 `ExpressionDecoder` 부호 위반 감사(Sign-Violation Diagnostics)**
   - V1에서 발견된 저순위 `-` 토큰의 미세 양수 잔차 버그(`+0.0026` - `+0.0043`)를 공식 미수정 디코더 그대로 유지하면서 매 추론마다 `sign_violation_count`, `max_sign_violation`을 자동 계측하고, 선택적 `clamp_sign=True` 민감도 분석을 병행합니다.
6. **단일 진실 공급원(`auditcell_v2`) + 자가 부트스트랩 턴키 노트북 + 원자적 체크포인트**
   - 모든 핵심 수학·통계·파서·체크포인트·패리티 검증 코드는 `v2/auditcell_v2/`에 모듈화해 로컬 `pytest`로 검증하고, `v2/build_notebooks.py`가 동일한 검증 모듈을 턴키 Colab 노트북에 자동 동기화합니다.
   - 추론 1건(또는 1배치) 완료 즉시 Google Drive JSONL에 `flush + os.fsync`로 기록하므로 런타임이 중간에 종료되어도 재실행 시 완료된 키를 자동 건너뛰고 손상된 마지막 줄을 안전 복구합니다.

---

## 3. V2 전체 실험 매트릭스 및 단계별 구성

### 전체 파이프라인 요약 (5개 노트북)

| 단계 | 노트북 | 권장 런타임 | 추론 규모 | 예상 시간 | 예상 CU | 핵심 산출물 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **NB0** | `v2_nb0_build_manifest_and_ground_truth.ipynb` | CPU | 0회 | 약 3-5분 | 0 CU | `v2_experiment_manifest.json`, Tahoe/K562 습식 정답 캐시, 30약물x7변형 SMILES + BPE 토큰 거리표 |
| **NB1** | `v2_nb1_parity_gate_and_smiles_audit.ipynb` | L4 또는 A100 (`bf16`) | 약 530-545회 | L4 단일 약 12-13시간(4분할 탭당 약 3-3.5시간) / A100 약 20-30분 | 약 5-8 CU(A100) / 약 30-40 CU(L4 `bs=1`) | `parity_gate.json`, `exp2_smiles_audit.jsonl`, `exp2_stochastic_summary.json`, BPE 거리-붕괴 회귀 결과 |
| **NB2** | `v2_nb2_ground_truth_and_quantization_benchmark.ipynb` | L4 또는 A100 (`bf16` + 4-bit) | 약 326회 | L4 단일 약 11-12시간(4분할 탭당 약 3시간) / A100 약 15-20분 | 약 4-5 CU(A100) / 약 25-30 CU(L4 `bs=1`) | `exp1_ground_truth_tahoe.jsonl`, `exp4_quantization_15drugs.jsonl`, 5대 기준선 스코어카드 |
| **NB3** | `v2_nb3_n100_repurposing_and_k562_crispr.ipynb` | A100 권장 (L4 가능, `bf16`) | 약 920회 (`n=100` 기본) | A100 4분할 탭당 약 4-5시간 / L4 4분할 탭당 약 8-9시간 | 약 10-15 CU(배치 통과 시) / 약 60-90 CU(`bs=1`) | `exp3a_repurposing_n100.jsonl`, `exp3b_k562_crispr.jsonl`, 고정 프롬프트·K562 통계표 |
| **NB4** | `v2_nb4_analysis_figures_and_verify.ipynb` | CPU | 0회 | 약 2-3분 | 0 CU | 300 DPI PNG + 벡터 PDF 그림 일체, `auditcell_v2_verified_results.json`, `SHA256SUMS_V2.txt`, Fail-Closed 검증 통과 로그 |
| **합계** | **전체 V2 완주** | **CPU + L4/A100** | **약 1,700-1,800회** | **총 약 2-3시간** | **약 20-30 CU** | **가용 940 CU 중 약 3% 소모 (여유율 96% 이상)** |

> **참고**: `NB3`은 `N_CELLS = 100`(전체 `controls_sample.json` Tahoe 세포)이 기본값이며, 필요 시 `N_CELLS = 50`으로 낮춰 실행 시간을 절반으로 줄일 수 있습니다. 단, 940 CU 여유가 매우 크므로 **A100에서 `N_CELLS = 100` 전수 실행**을 권장합니다.

---

### 세부 실험 설계

#### Exp 0 & Gate: 데이터 정합성 매니페스트 & Batch-vs-Single 패리티 게이트
- **매니페스트 고정 (`NB0`)**:
  - `tahoebio/Tahoe-100M`의 `metadata/drug_metadata.parquet`, `metadata/cell_line_metadata.parquet`, `metadata/pseudobulk_differential_expression/*.parquet` 로드.
  - 농도 컬럼이 존재하는 경우 약물별 표준 농도(V1 핵심 5종은 V1 실측 농도 우선, 그 외 약물은 최빈·최고 농도)를 정규화 선정하고, 습식 정답 집계 시 **동일 농도 행만 필터링**해 다중 농도 혼입을 차단합니다. 또한 `cell_line_metadata`에서 세포주 별칭 브리지(`cell_line_alias_map`: 세포주명/CVCL/DepMap ID)를 구축합니다.
  - 우선 포함 필수 약물(V1 핵심 5종: Simvastatin, Panobinostat, Celecoxib, Niclosamide, Trametinib + DMSO)을 확인하고, Tahoe-100M pseudobulk에 실제 존재하는 약물 중 **화학적 구조 다양성**(방향족 헤테로고리, 키랄 입체중심 다수, 비방향족/지방족, 할로겐/불소 치환, 대사/키나아제/후성유전/항염증 기전)을 최대화하도록 **총 30종**을 결정론적으로 선정합니다.
  - 각 약물별로 7종 SMILES(`Tahoe_Orig`, `RDKit_Arom`, `PubChem_Kek`, `NoStereo`, `Rand1`, `Rand2`, `Rand3`)를 생성하고, `Tahoe_Orig`가 `RDKit_Arom`과 일치하는지 `PubChem_Kek`과 일치하는지 자동 분류합니다.
  - Replogle K562 CRISPR(`arcinstitute/ST-SE-Replogle`) 공개 저장소를 정찰해 직접 파싱 가능한 K562 pseudobulk parquet이 존재하는 경우 습식 정답을 병합하고, 미제공 시(`k562_gt_available=False`, 실제 봉인 실행 결과) `kg_sentences.json`과 K562 유전자 집합 교집합에서 **12종 표적 유전자**(필수 포함: `MYC`, `HSPA5` + 우선순위 표적 10종)를 선정해 내부 프롬프트 민감도 감사를 수행합니다.
- **패리티 게이트 (`NB1` 1단계)**:
  - 길이 분포가 서로 다른 8개 프롬프트에서 `batch_size=1` vs `2` vs `4` vs `8` (`do_sample=False`, `bfloat16`, `max_new_tokens=2048`, `padding_side="left"`) 비교.
  - 통과 기준 미달 또는 CUDA OOM 시 캐시를 해제하고 하위 배치로 자동 폴백하며(실제 L4 실측에서 `bs=2` `mean_r_res=0.9088`, `bs=4` `mean_r_res=0.8910`으로 미달해 `certified_batch_size=1` 자동 인증), 결과(`parity_gate.json`)는 최종 검증기(`verify_auditcell_v2.py`)의 필수 통과 항목입니다.

#### Exp 1: Tahoe-100M A549 습식 참조 대조 & 5대 단순 기준선 벤치마크 (`NB2`)
- **조건**: 30종 약물(Tahoe-100M 실측 농도 및 `Tahoe_Orig` SMILES 사용) + `DMSO` 대조군, 총 31조건 x `n=10` 세포 = 310회 (`bf16`, `max_new_tokens=2048`, greedy).
- **세포주 참조 전략**: `controls_sample.json`의 Tahoe 100세포에는 세포주 메타데이터가 없으므로(`n_exact_cell_line_matches=0`), 14개 플레이트를 100% 포괄하는 대표 표준 세포주 **A549 (`ACH-000681`)**의 농도 매칭 pseudobulk LFC를 외부 참조 기준으로 사용합니다.
- **비교 대상(5대 예측기 + Clipped 평균 기준선)**:
  1. `Zero_Change` ($\hat{\Delta} = 0$)
  2. `Mean_Delta_Global` (Unclipped $\Delta_{\text{global}}$ 및 비음수 클리핑 일치 `Mean_Delta_Global_Clipped`)
  3. `CellGemma_Raw` ($\text{LFC}_{\text{full}}$)
  4. `CellGemma_Residual` ($\text{LFC}_{\text{res}}$)
  5. `CellGemma_VehicleCal` ($\text{LFC}_{\text{full}}(\text{drug}) - \text{LFC}_{\text{full}}(\text{DMSO})$)
- **핵심 검정**: 30종 약물 전반(`n=30`) 및 비-상수 잔차 발화 부분집합(`strict n=8`)에서 `CellGemma_Raw`, `CellGemma_Residual`, `CellGemma_VehicleCal`이 `Mean_Delta_Global` (Unclipped/Clipped) 대비 Top-50/100 DEG 상관관계($r, \rho$)와 희소성·조건부 방향 정확도(`clamp_sign=False` vs `True`)를 어떻게 보이는지 정량 검증합니다.

#### Exp 2: 30종 약물 SMILES 표기 비불변성 전면 감사 & 편집 거리 연관 분석 (`NB1`)
- **조건**: 30종 약물 x 7종 SMILES 변형 x 2개 대표 세포(`C0`, `C4`, Name-blinded `Unknown_Compound`) = **420회** + DMSO 2회 (`bf16`, `max_new_tokens=2048`, greedy) + 대표 10종 약물 x 3종 변형 x 3시드(`temp=0.7`) = 90회 민감도 대조.
- **정량 지표**:
  - 내부 일관성: `Tahoe_Orig` 기준 `r_res`, `r_full`, `Jac100`, `sign_flip_pct` 및 방향족 19종/비방향족 11종 층화 요약.
  - **외부 참조 정확도 변화**: 7종 각 SMILES 변형으로 예측한 결과를 Tahoe-100M A549 참조 LFC와 대조해 `Delta_r_vs_GroundTruth`를 산출합니다.
  - **약물 단위 연관 분석**: 동일 입체이성질체(`exact_isomer`) 군을 대상으로 전체 300행 및 중복 제거 고유 278행에서 약물 단위(`n=30`) Spearman $\rho$, 10,000회 순열 p, 부트스트랩 95% CI를 산출하고, `NoStereo`는 입체중심 유무(`has_stereocenters`)로 별도 집계합니다.

#### Exp 3: `n=100` `bf16` 고정 프롬프트 사례 연구 & K562 CRISPR 프롬프트 민감도 감사 (`NB3`)
- **Block 3A (`tahoe` 고정 프롬프트 약물 재창출 사례 연구)**:
  - 6개 고정 조건(`DMSO_0.05`, `Simva_0.05`, `Simva_0.5`, `Simva_5.0`, `Niclo_5.0`, `Cele_5.0`) x **`n=100` 세포**(`C0-C99`) = **600회** (`bf16`, `max_new_tokens=2048`, greedy) + `n=10` 세포(`C0-C9`) `temp=0.7` 확률적 재현 60회.
  - `controls_sample.json`에 세포주 메타데이터가 없어(`UNKNOWN`) 세포주 층화는 가드(`exclude_unknown=True` -> 빈 목록)로 차단하고, 전체 `n=100` 고정 프롬프트 코호트에 대해 5대 경로 모듈 및 핵심 마커(`B2M`, `HLA-B`, `STAT1`, `GAPDH`)의 대응표본 Wilcoxon + 10,000-부트스트랩 95% CI + Cohen's $d_z$ + BH-FDR, B2M 토큰 발화율, 그리고 **Stage 2 `clamp_sign=True` 민감도표**를 산출합니다.
- **Block 3B (`k562` CRISPR 프롬프트 민감도 및 KG 절제 확장 감사)**:
  - 12종 유전자 표적(`KG` vs `NoKG`, 24조건) + 2종 비활성 대조(`CRISPR_NTC`, `CRISPR_FakeGene`) x `n=10` K562 세포 = **260회** (`bf16`, `max_new_tokens=2048`).
  - 본 봉인 실행에서는 Replogle K562 습식 parquet이 가용하지 않아(`k562_gt_available=False`, `n_replogle_gt_targets_scored=0`), 습식 정답 채점 없이 `KG`, `NoKG`, `Null: NTC`, `Null: FakeGene` 간 L2 노름 비(`l2_vs_md`) 및 잔차 상관(`r_res`)을 정량 감사합니다.

#### Exp 4: 4-bit NF4 vs `bfloat16` 확장 양자화 벤치마크 (`NB2` 말미)
- V1의 6종 약물에서 **15종 약물 + 4-bit DMSO 차량 기준선**(`max_new_tokens=2048`, greedy, 동일 GPU)로 확장하여 `bfloat16` 대비 4-bit NF4(`bnb_4bit_compute_dtype=torch.bfloat16`)의 잔차 상관관계, 부호 반전율, **습식 정답 대비 Raw 및 동일 정밀도 VehicleCal 정확도 차이($\Delta r_{\text{GT}}$)**를 정밀 검증합니다.

---

## 4. 권장 실행 순서 및 체크리스트

1. **사전 준비 (로컬)**:
   - `C:\Users\USER\.gemini\antigravity\scratch\certmat\.venv\Scripts\python.exe -m pytest v2/tests` 통과 확인.
   - `verify_auditcell.py` (V1 20/20 SHA-256) 및 `v2/verify_auditcell_v2.py --mode code` 통과 확인.
2. **Step 1 (`NB0`, CPU, 약 3-5분, 0 CU)**:
   - Colab에서 `v2_nb0_build_manifest_and_ground_truth.ipynb` 실행 -> Google Drive `/content/drive/MyDrive/AuditCell_V2/artifacts/`에 매니페스트 및 습식 정답 캐시 저장.
   - 출력 요약에서 `Tahoe_Orig == RDKit_Arom` 비율 및 30종 약물·12종 K562 표적 커버리지 확인.
3. **Step 2 (`NB1`, A100 또는 L4, 약 20-60분, 약 5-8 CU)**:
   - 패리티 게이트 자동 통과 여부(`parity_gate.json`) 확인 후 30약물 x 7변형 SMILES 감사 완주.
   - 완료 시 런타임 자동 해제(`runtime.unassign()`).
4. **Step 3 (`NB2`, A100 또는 L4, 약 15-45분, 약 4-5 CU)**:
   - 30종 약물 습식 정답 대조 + 5대 기준선 스코어카드 + 15종 약물 4-bit 양자화 벤치마크 실행.
5. **Step 4 (`NB3`, A100 권장, 약 45-60분, 약 10-15 CU)**:
   - `n=100` `bf16` 2048-토큰 상한 고정 프롬프트 사례 연구 + `n=10` K562 CRISPR 프롬프트 민감도 감사 실행.
6. **Step 5 (`NB4`, CPU, 약 2-3분, 0 CU)**:
   - 전체 JSONL 집계, 통계 검정, Stage 2 `clamp_sign=True` 민감도표, 300 DPI 출판용 그림 4종 생성, 24-파일 `SHA256SUMS_V2.txt` 봉인, `verify_auditcell_v2.py --mode full --min-cells 100` 최종 PASS 확인.

---

## 5. 리스크 관리 및 Fail-Closed 안전장치

| 잠재 리스크 | 선제 대응 메커니즘 |
| :--- | :--- |
| Colab 장시간 실행 중 세션 끊김 | 모든 추론을 1건/1배치 단위로 `flush + os.fsync` 원자적 JSONL 기록; 재실행 시 완료 `run_key` 자동 스킵 및 반쪽 JSON 라인 자동 격리 복구 |
| Left-padded 배치 추론 수치 불일치 / OOM | `NB1` 패리티 게이트에서 `bs=2 -> 4 -> 8` 자동 검증·OOM 안전 캐시 해제·하위 배치 폴백; 패리티 미인증 결과는 `verify_auditcell_v2.py --mode full`에서 즉시 실패 처리 |
| `tahoebio/Tahoe-100M` parquet 스키마/컬럼명 미세 변경 | `ground_truth.py`에 컬럼 별칭 매핑(`gene_name`/`gene`, `log2FoldChange`/`log2fc`/`lfc`, `padj`/`p_adj`, `Cell_ID_DepMap`/`cell_line`) 및 명시적 스키마 검증 탑재 |
| `controls_sample.json` 세포주 메타데이터 누락 | `cell_line_metadata` 별칭 브리지로 정확 매칭을 시도하되, 미매칭 시(`n_exact_cell_line_matches=0`) 14개 플레이트 완전 커버 단일 참조 세포주 A549(`ACH-000681`) 기준 대조로 명확히 기록하고 한계를 투명 공개 |
| Gemma 4 FP16 로짓 오버플로 | 모든 4-bit 및 풀 정밀도 경로에서 `torch.bfloat16` 강제(`float16` 금지) |
| Colab CU 낭비 | 각 GPU 노트북 마지막 셀에 정상 완료 후 `runtime.unassign()` 자동 해제 옵션 탑재(`AUTO_UNASSIGN=True` 기본 활성; 디버깅 시 `False` 전환 가능) |
