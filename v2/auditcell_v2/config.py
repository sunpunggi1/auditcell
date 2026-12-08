"""AuditCell V2 고정 상수 및 실험 설정 모듈."""

from dataclasses import dataclass
from typing import Dict, List, Tuple

# 고정된 CellGemma 모델 및 커밋 해시
MODEL_ID: str = "google/cellgemma-e4b"
PINNED_COMMIT_SHA: str = "6212145e0131d3744171739ea5232afc6aaa7c76"
CONTROLS_SHA256_PREFIX: str = "3b8508d709bff931"

# 외부 습식(Wet-lab) 데이터셋 식별자
TAHOE_DATASET_ID: str = "tahoebio/Tahoe-100M"
REPLOGLE_HF_DATASET_ID: str = "arcinstitute/ST-SE-Replogle"

# 공식 CellGemma 프롬프트 서문 (V1 및 공식 체크포인트와 100% 동일)
CELLGEMMA_PREAMBLE: str = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

# V2 기본 생성 파라미터 (절단 결합 왜곡 제거를 위해 max_new_tokens=2048 표준화)
DEFAULT_MAX_NEW_TOKENS: int = 2048
DEFAULT_TOP_K_GENES: int = 1000
DEFAULT_SEED: int = 42
DEFAULT_DRIVE_ROOT: str = "/content/drive/MyDrive/AuditCell_V2"

# V1과 동일하게 유지하는 5대 생물학적 경로 모듈
PATHWAY_MODULES: Dict[str, List[str]] = {
    "Immune_Vis": [
        "HLA-A", "HLA-B", "HLA-C", "HLA-E", "B2M", "TAPBP",
        "STAT1", "RIGI", "IFIT1", "IFIT3", "MX1", "OAS3",
    ],
    "Mito_OXPHOS": [
        "MT-CO1", "MT-CO3", "MT-ND1", "MT-ND2",
        "MT-ND4", "MT-ND5", "MT-ATP6", "MT-CYB",
    ],
    "Hypoxia_Invas": [
        "SERPINE1", "FNDC3B", "NDRG1", "CA12",
        "GAPDH", "LDHA", "HIF1A", "VEGFA", "MDM2",
    ],
    "Stress_ISR": [
        "PPP1R15A", "HSP90AB1", "HSP90AA1", "HSP90B1",
        "MT2A", "ATF4", "HSPA5",
    ],
    "Lipid_Synth": [
        "SCD", "ACACA", "SREBF2", "ACSL3", "ACSL4",
    ],
}

# V1 핵심 약물 5종 + DMSO 고정 SMILES (연속성 대조 및 우선 선정 시드)
CORE_V1_DRUGS: Dict[str, str] = {
    "DMSO": "CS(=O)C",
    "Simvastatin": "CCC(C)(C)C(=O)O[C@H]1C[C@H](C=C2[C@H]1[C@H]([C@H](C=C2)C)CC[C@@H]3C[C@H](CC(=O)O3)O)C",
    "Panobinostat": "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
    "Celecoxib": "CC1=CC=C(C=C1)C1=CC(=NN1C1=CC=C(C=C1)S(N)(=O)=O)C(F)(F)F",
    "Niclosamide": "OC1=C(C=C(Cl)C=C1)C(=O)NC1=CC=C(C=C1Cl)[N+]([O-])=O",
    "Trametinib": "Cc1c2c(c(Nc3ccc(cc3F)I)n(C)c1=O)c(=O)n(C4CC4)c(=O)n2-c5cccc(c5)NC(=O)C",
}

# V2-Exp 3A 약물 재창출 6대 고정 조건 (V1 Phase 3B와 1:1 호환)
REPURPOSING_CONDITIONS_6: List[Tuple[str, str, str, str]] = [
    ("DMSO_0.05", "DMSO", CORE_V1_DRUGS["DMSO"], "0.05 uM"),
    ("Simva_0.05", "Simvastatin", CORE_V1_DRUGS["Simvastatin"], "0.05 uM"),
    ("Simva_0.5", "Simvastatin", CORE_V1_DRUGS["Simvastatin"], "0.5 uM"),
    ("Simva_5.0", "Simvastatin", CORE_V1_DRUGS["Simvastatin"], "5.0 uM"),
    ("Niclo_5.0", "Niclosamide", CORE_V1_DRUGS["Niclosamide"], "5.0 uM"),
    ("Cele_5.0", "Celecoxib", CORE_V1_DRUGS["Celecoxib"], "5.0 uM"),
]

# V2-Exp 3A 사전 등록 가설 검정 쌍 (V1 Phase 3B 13개 가설 계승)
REPURPOSING_HYPOTHESIS_TESTS: List[Tuple[str, str, str, str]] = [
    ("Simva_5.0", "Simva_0.5", "B2M", "Simvastatin Dose Cliff (5.0 vs 0.5 uM)"),
    ("Simva_5.0", "Simva_0.5", "HLA-B", "Simvastatin Dose Cliff (5.0 vs 0.5 uM)"),
    ("Simva_5.0", "Simva_0.5", "Immune_Vis", "Simvastatin Dose Cliff (5.0 vs 0.5 uM)"),
    ("Simva_5.0", "Simva_0.5", "Mito_OXPHOS", "Simvastatin Dose Cliff (5.0 vs 0.5 uM)"),
    ("Simva_5.0", "DMSO_0.05", "B2M", "Simvastatin 5.0 uM vs DMSO Vehicle"),
    ("Simva_5.0", "DMSO_0.05", "Mito_OXPHOS", "Simvastatin 5.0 uM vs DMSO Vehicle"),
    ("Simva_0.05", "DMSO_0.05", "B2M", "Simvastatin Low-Dose 0.05 uM vs DMSO"),
    ("Niclo_5.0", "DMSO_0.05", "B2M", "Niclosamide 5.0 uM vs DMSO Vehicle"),
    ("Niclo_5.0", "DMSO_0.05", "GAPDH", "Niclosamide 5.0 uM vs DMSO Vehicle"),
    ("Cele_5.0", "DMSO_0.05", "B2M", "Celecoxib 5.0 uM vs DMSO Vehicle"),
    ("Cele_5.0", "DMSO_0.05", "Lipid_Synth", "Celecoxib 5.0 uM vs DMSO Vehicle"),
    ("Cele_5.0", "Simva_5.0", "B2M", "Celecoxib vs Simvastatin (both 5.0 uM)"),
    ("Cele_5.0", "Simva_5.0", "Immune_Vis", "Celecoxib vs Simvastatin (both 5.0 uM)"),
]

# V2-Exp 2 7종 SMILES 표기 변형 표준 순서
SMILES_VARIANT_NAMES: Tuple[str, ...] = (
    "Tahoe_Orig",
    "RDKit_Arom",
    "PubChem_Kek",
    "NoStereo",
    "Rand1",
    "Rand2",
    "Rand3",
)

# V2-Exp 3B K562 CRISPR 우선 표적 후보 (Replogle K562 및 kg_sentences.json 교집합 우선 사용)
K562_PRIORITY_TARGETS: Tuple[str, ...] = (
    "MYC", "HSPA5", "EIF3A", "RPL5", "RPS6", "POLR2A",
    "HSPD1", "PSMA1", "ATP5F1A", "DDX3X", "SF3B1", "CDK9",
    "BCR", "ABL1", "GATA1", "HBG1", "NFE2", "TP53",
)


@dataclass(frozen=True)
class ParityThresholds:
    """Batch-vs-Single 패리티 게이트 Fail-Closed 통과 기준."""

    min_mean_r_res: float = 0.995
    min_worst_r_res: float = 0.985
    max_sign_flip_pct: float = 0.5
    max_abs_lfc_diff: float = 0.02
    min_mean_r_full: float = 0.995
