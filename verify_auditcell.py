#!/usr/bin/env python3
"""AuditCell fail-closed statistical & SHA-256 artifact verification suite."""
import hashlib, json, os
import numpy as np
from scipy.stats import wilcoxon

BASE = os.path.dirname(os.path.abspath(__file__))

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    checked = 0
    with open(os.path.join(BASE, "SHA256SUMS.txt"), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            expected, rel = line.split("  ", 1)
            assert sha256_file(os.path.join(BASE, rel)) == expected, f"Mismatch: {rel}"
            checked += 1

    with open(os.path.join(BASE, "data", "auditcell_verified_results.json"), encoding="utf-8") as f:
        d = json.load(f)

    assert len(d["phase0_decoders"]) == 13
    mean_q4 = float(np.mean(d["phase2d_quantization"]))
    mean_seed = float(np.mean(d["phase2c_seeds_r"]))
    mean_kek = float(np.mean(d["phase2a_smiles_bf16"]["kek_ns"][1:]))
    mean_rnd = float(np.mean(
        d["phase2a_smiles_bf16"]["rand1"]
        + d["phase2a_smiles_bf16"]["rand2"]
        + d["phase2a_smiles_bf16"]["rand3"]
    ))
    assert abs(mean_q4 - 0.8514) < 1e-3
    assert abs(mean_seed - 0.8369) < 1e-3
    assert abs(mean_kek - 0.2913) < 1e-3
    assert abs(mean_rnd - 0.3309) < 1e-3

    p3 = d["phase3b_n10"]
    diff_b2m = np.array(p3["Simva_5.0"]["B2M"]) - np.array(p3["Simva_0.5"]["B2M"])
    assert np.all(diff_b2m < 0) and abs(float(np.mean(diff_b2m)) - (-0.1229)) < 1e-3
    p_b2m = float(wilcoxon(diff_b2m, alternative="two-sided").pvalue)
    assert abs(p_b2m - 0.001953125) < 1e-6

    diff_lipid = np.array(p3["Cele_5.0"]["Lipid_Synth"]) - np.array(p3["DMSO_0.05"]["Lipid_Synth"])
    assert np.all(diff_lipid < 0)
    p_lipid = float(wilcoxon(diff_lipid, alternative="two-sided").pvalue)
    assert abs(p_lipid - 0.001953125) < 1e-6

    diff_cele_b2m = np.array(p3["Cele_5.0"]["B2M"]) - np.array(p3["DMSO_0.05"]["B2M"])
    assert np.all(np.abs(diff_cele_b2m) < 1e-12)

    print(f"[PASS] Verified {checked}/{checked} SHA-256 artifact locks (0 failures).")
    print(f"[PASS] Fidelity means: 4-bit={mean_q4:.4f}, 5-seed={mean_seed:.4f}, Kekule={mean_kek:.4f}, Random={mean_rnd:.4f}.")
    print(f"[PASS] Paired n=10 Wilcoxon exact checks: Simva B2M p={p_b2m:.5f}, Cele Lipid p={p_lipid:.5f} (0 failures).")

if __name__ == "__main__":
    main()
