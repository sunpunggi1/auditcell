# AuditCell: Forensic Auditing of the CellGemma Virtual Cell Foundation Model

Fail-closed forensic audit of Google DeepMind's `google/cellgemma-e4b` (commit `6212145e0131d3744171739ea5232afc6aaa7c76`).

## Key Findings
- **13/13 Stage 2 `ExpressionDecoder` mathematical audit**: rank-0 truncation coupling distortion up to `-62.6%`.
- **Cross-modality null-perturbation non-inversion**: `tahoe` inert drugs `1.72-1.93x`, `k562` CRISPR NTC/fake genes `1.44-1.51x`.
- **2x2 Name vs. SMILES causal conflict audit**: `12/12` unanimous `SMILES_WINS`.
- **Prompt-serialization fragility in official `bfloat16`**: RDKit aromatic vs. PubChem Kekule mean `r = 0.291`; randomized valid SMILES up to `73.3%` sign flips; `k562` CRISPR No-KG `r = 0.391`.
- **First formal `bfloat16` vs. 4-bit NF4 benchmark**: `r = 0.851`, `0.0%` sign flips across 6/6 perturbations.
- **Calibrated `n=10` multi-cell drug repurposing validation**: Simvastatin 5.0 uM MHC-I cliff 10/10 (Wilcoxon `p = 0.00195`, BH-FDR `0.00317`); Celecoxib immune-sparing lipogenesis suppression 10/10 (FDR `0.00317`).

## Quick Verification
```bash
pip install numpy scipy
python verify_auditcell.py
```

## Repository Layout
```text
auditcell/
├── AuditCell_preprint.pdf             # Compiled 9-page preprint manuscript
├── main.tex                           # LaTeX source
├── notebooks/                         # End-to-end Colab notebooks with raw GPU logs
│   ├── phase0_decoder_math_audit.ipynb
│   ├── phase1_null_drift_and_causal_conflict.ipynb
│   ├── phase2_bf16_smiles_truncation_quantization.ipynb
│   ├── phase3_crispr_and_n10_repurposing.ipynb
│   └── phase4_build_figures_and_paper.ipynb
├── data/
│   └── auditcell_verified_results.json # Verified summary & n=10 paired statistics
├── figures/                           # 300 DPI PNG + vector PDF figures (fig1-fig5)
├── verify_auditcell.py                # Fail-closed statistical & SHA-256 verifier
└── SHA256SUMS.txt                     # SHA-256 locks for 20 core artifacts
```

## License
MIT License.
