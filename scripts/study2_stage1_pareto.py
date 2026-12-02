"""Study 2 Stage 1: Score all 47 cached OI 425S drug perturbations with the Multi-Objective OI Steering Index
and identify Pareto-optimal scaffolds for ChEMBL + RDKit virtual SAR (Stage 2).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cache_utils import load_cache_npz

BASE = Path("/Users/garrettgloeb/.gemini/antigravity/scratch/cellgemma-studies")
RES_DIR = BASE / "results"
CACHE_DIR = RES_DIR / "study1_lfc_cache"
DATA_DIR = BASE / "data"

STEER_MODULES = {
    "Folding_ECM_Up": [
        "P4HB", "P3H1", "CRTAP", "FKBP10", "PLOD2", "SERPINH1",
        "HSPA5", "HSP90B1", "DNAJB9", "CALR", "CANX", "HYOU1",
        "PDIA4", "SQSTM1", "P4HA1", "COL1A1", "COL1A2", "COL6A1", "COL6A2",
    ],
    "Osteo_Redox_Up": [
        "RUNX2", "SP7", "ALPL", "BGLAP", "SPP1", "CTNNB1", "LRP5",
        "TNFRSF11B", "GPX4", "SLC7A11", "NFE2L2", "NFE2L1", "TXNRD1", "SUCO", "EIF1",
    ],
    "TGFb_Fibrosis_Axis": [
        "TGFBR1", "TGFBR2", "SMAD3", "SMAD2", "SERPINE1", "CCN2",
        "POSTN", "ACTA2", "SPARC", "TIMP1", "IGFBP5", "COL11A1",
    ],
    "Apoptotic_Inflamm_Axis": [
        "DDIT3", "ATF4", "PPP1R15A", "TRIB3", "IL6", "CCL2",
        "IL33", "TNF", "IL1B", "SFRP1", "TNFSF11",
    ],
    "Mito_Housekeeping_Axis": [
        "MT-CO1", "MT-CO2", "MT-CO3", "MT-ATP6", "MT-ND1", "MT-ND4",
        "EEF2", "EEF1A1", "RPLP1", "RPS3",
    ],
}


def compute_steering_metrics(vec: np.ndarray, g2i: dict[str, int]) -> dict[str, float]:
    out = {}
    for mname, mgenes in STEER_MODULES.items():
        idxs = [g2i[g] for g in mgenes if g in g2i]
        vals = vec[idxs] if idxs else np.array([0.0])
        out[mname] = float(vals.mean())
        out[f"{mname}_sum"] = float(vals.sum())
        out[f"{mname}_hits"] = int(np.sum(np.abs(vals) > 1e-6))

    # Toxicity penalty: strong negative drop in mito/housekeeping below -0.05
    mito_drop = max(0.0, -out["Mito_Housekeeping_Axis"])
    raw_steer = (
        1.5 * out["Folding_ECM_Up"]
        + 1.0 * out["Osteo_Redox_Up"]
        - 1.5 * out["TGFb_Fibrosis_Axis"]
        - 1.0 * out["Apoptotic_Inflamm_Axis"]
        - 0.5 * mito_drop
    )
    out["raw_steer_score"] = raw_steer
    return out


def pareto_front(x_vals: np.ndarray, y_vals: np.ndarray) -> np.ndarray:
    """Return boolean mask of non-dominated points maximizing both x (Pro-Folding/Osteo) and y (Anti-Fibrosis/Stress)."""
    n = len(x_vals)
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i != j and (x_vals[j] >= x_vals[i] and y_vals[j] >= y_vals[i]) and (x_vals[j] > x_vals[i] or y_vals[j] > y_vals[i]):
                is_pareto[i] = False
                break
    return is_pareto


def main() -> None:
    drugs_meta = pd.read_csv(DATA_DIR / "oi_drug_library.csv").set_index("drug_name")
    recs = []
    seen = set()
    with open(RES_DIR / "study1_predictions.jsonl", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r["stage"] == "B" and r["run_id"] not in seen:
                seen.add(r["run_id"])
                recs.append(r)

    raw_vecs = {}
    genes = None
    for r in recs:
        arr = load_cache_npz(CACHE_DIR / f"{r['run_id']}.npz")
        genes = arr["genes"].tolist()
        raw_vecs[r["label"]] = arr["residual_vec"].astype(np.float64)

    g2i = {g: i for i, g in enumerate(genes)}
    mat = np.vstack(list(raw_vecs.values()))
    cohort_mean = mat.mean(axis=0)

    rows = []
    for r in recs:
        lbl = r["label"]
        v_raw = raw_vecs[lbl]
        v_cent = v_raw - cohort_mean
        m_raw = compute_steering_metrics(v_raw, g2i)
        m_cent = compute_steering_metrics(v_cent, g2i)

        pro_anabolic = 1.5 * m_raw["Folding_ECM_Up"] + 1.0 * m_raw["Osteo_Redox_Up"]
        anti_catabolic = -1.5 * m_raw["TGFb_Fibrosis_Axis"] - 1.0 * m_raw["Apoptotic_Inflamm_Axis"]
        pro_cent = 1.5 * m_cent["Folding_ECM_Up"] + 1.0 * m_cent["Osteo_Redox_Up"]
        anti_cent = -1.5 * m_cent["TGFb_Fibrosis_Axis"] - 1.0 * m_cent["Apoptotic_Inflamm_Axis"]

        dm = drugs_meta.loc[lbl]
        rows.append({
            "drug_name": lbl,
            "cross_field_class": r["group"],
            "pubchem_cid": int(dm["pubchem_cid"]),
            "canonical_smiles": str(dm["canonical_smiles"]),
            "concentration_um": float(dm["concentration_um"]),
            "mw": float(dm["mw"]),
            "clogp": float(dm["clogp"]),
            "Folding_ECM_Up": round(m_raw["Folding_ECM_Up"], 5),
            "Osteo_Redox_Up": round(m_raw["Osteo_Redox_Up"], 5),
            "TGFb_Fibrosis_Axis": round(m_raw["TGFb_Fibrosis_Axis"], 5),
            "Apoptotic_Inflamm_Axis": round(m_raw["Apoptotic_Inflamm_Axis"], 5),
            "pro_anabolic_raw": round(pro_anabolic, 5),
            "anti_catabolic_raw": round(anti_catabolic, 5),
            "raw_steer_score": round(m_raw["raw_steer_score"], 5),
            "cent_steer_score": round(m_cent["raw_steer_score"], 5),
            "pro_anabolic_cent": round(pro_cent, 5),
            "anti_catabolic_cent": round(anti_cent, 5),
        })

    df = pd.DataFrame(rows)
    df["is_pareto_raw"] = pareto_front(df["pro_anabolic_raw"].values, df["anti_catabolic_raw"].values)
    df["is_pareto_cent"] = pareto_front(df["pro_anabolic_cent"].values, df["anti_catabolic_cent"].values)

    # Combined rank score (raw + centered steering z-average)
    df["steer_z"] = (
        (df["raw_steer_score"] - df["raw_steer_score"].mean()) / df["raw_steer_score"].std()
        + (df["cent_steer_score"] - df["cent_steer_score"].mean()) / df["cent_steer_score"].std()
    ) / 2.0
    df = df.sort_values("steer_z", ascending=False)
    df.to_csv(RES_DIR / "study2_stage1_pareto_baseline.csv", index=False)

    print("=== Study 2 Stage 1: Top 20 Steering Candidates & Pareto Frontier ===")
    cols = ["drug_name", "cross_field_class", "steer_z", "raw_steer_score", "cent_steer_score", "Folding_ECM_Up", "Osteo_Redox_Up", "TGFb_Fibrosis_Axis", "is_pareto_raw", "is_pareto_cent"]
    print(df[cols].head(20).to_string(index=False))
    print("\nPareto-optimal (raw):", df.loc[df["is_pareto_raw"], "drug_name"].tolist())
    print("Pareto-optimal (centered):", df.loc[df["is_pareto_cent"], "drug_name"].tolist())


if __name__ == "__main__":
    main()
