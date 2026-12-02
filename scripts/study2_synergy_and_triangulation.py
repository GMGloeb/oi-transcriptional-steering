"""Study 2 Post-Inference Analysis: SAR Structure-Transcriptome Deltas, Bliss Combinatorial Synergy,
and Reactome/STRING Triangulation on Steered OI Programs.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from cache_utils import load_cache_npz

BASE = Path("/Users/garrettgloeb/.gemini/antigravity/scratch/cellgemma-studies")
RES_DIR = BASE / "results"
S1_CACHE = RES_DIR / "study1_lfc_cache"
S2_CACHE = RES_DIR / "study2_lfc_cache"
UV_BIN = os.path.expanduser("~/.local/bin/uv")
REACTOME_SCRIPT = Path("/Users/garrettgloeb/.gemini/config/plugins/structural-biology/skills/reactome_database/scripts/reactome_analysis.py")
STRING_SCRIPT = Path("/Users/garrettgloeb/.gemini/config/plugins/structural-biology/skills/string_database/scripts/string_cli.py")


def load_vec(run_id: str, cache_dir: Path) -> tuple[list[str], np.ndarray]:
    arr = load_cache_npz(cache_dir / f"{run_id}.npz")
    return arr["genes"].tolist(), arr["residual_vec"].astype(np.float64)


def main() -> None:
    df = pd.read_csv(RES_DIR / "study2_sar_and_combos.csv")

    # 1. SAR Deltas vs. Parent Drug
    parents = df[df["stage"] == "S1_Parent"].set_index("label")
    parent_lookup = {
        "HDACi_Series": "Panobinostat",
        "ISRIB_Series": "ISRIB",
        "CBZ_Series": "Carbamazepine",
    }
    sar = df[df["stage"] == "S2_SAR"].copy()
    sar["parent_drug"] = sar["family"].map(parent_lookup)
    sar["delta_steer_z_vs_parent"] = [
        round(float(r["steer_z"]) - float(parents.loc[r["parent_drug"], "steer_z"]), 4)
        for _, r in sar.iterrows()
    ]
    sar["delta_vs_Vorinostat"] = [
        round(float(r["steer_z"]) - float(parents.loc["Vorinostat", "steer_z"]), 4)
        if r["family"] == "HDACi_Series"
        else np.nan
        for _, r in sar.iterrows()
    ]
    sar.sort_values(["family", "steer_z"], ascending=[True, False]).to_csv(
        RES_DIR / "study2_sar_deltas.csv", index=False
    )

    print("=== Study 2 SAR Summary (Relative to Parent Scaffold) ===")
    print(
        sar.sort_values(["family", "steer_z"], ascending=[True, False])[
            ["family", "label", "steer_z", "delta_steer_z_vs_parent", "Folding_ECM_Up", "Osteo_Redox_Up", "TGFb_Fibrosis_Axis", "sa_score", "clogp"]
        ].to_string(index=False)
    )

    # 2. Bliss-like Synergy Quantification for Stage 3 Combos
    s3 = df[df["stage"] == "S3_Combo"].copy()
    all_idx = df.set_index("label")
    synergy_rows = []
    for _, row in s3[s3["kind"].isin(["drug_drug_combo", "drug_crispr_combo"])].iterrows():
        parts = [p.strip() for p in str(row["label"]).split("+")]
        if len(parts) != 2:
            continue
        a, b = parts
        if a not in all_idx.index or b not in all_idx.index:
            continue
        ra = all_idx.loc[a]
        rb = all_idx.loc[b]
        if isinstance(ra, pd.DataFrame):
            ra = ra.iloc[0]
        if isinstance(rb, pd.DataFrame):
            rb = rb.iloc[0]
        expected_raw = float(ra["raw_steer_score"]) + float(rb["raw_steer_score"])
        observed_raw = float(row["raw_steer_score"])
        synergy_raw = observed_raw - expected_raw

        expected_fold = float(ra["Folding_ECM_Up"]) + float(rb["Folding_ECM_Up"])
        observed_fold = float(row["Folding_ECM_Up"])

        expected_tgfb = float(ra["TGFb_Fibrosis_Axis"]) + float(rb["TGFb_Fibrosis_Axis"])
        observed_tgfb = float(row["TGFb_Fibrosis_Axis"])

        synergy_rows.append({
            "combo_label": row["label"],
            "kind": row["kind"],
            "combo_steer_z": float(row["steer_z"]),
            "obs_raw_steer": round(observed_raw, 5),
            "exp_additive_raw": round(expected_raw, 5),
            "bliss_synergy_raw": round(synergy_raw, 5),
            "obs_Folding_ECM": round(observed_fold, 5),
            "exp_Folding_ECM": round(expected_fold, 5),
            "obs_TGFb_Fibrosis": round(observed_tgfb, 5),
            "exp_TGFb_Fibrosis": round(expected_tgfb, 5),
        })
    syn_df = pd.DataFrame(synergy_rows).sort_values("bliss_synergy_raw", ascending=False)
    syn_df.to_csv(RES_DIR / "study2_bliss_synergy.csv", index=False)
    print("\n=== Study 2 Combinatorial Bliss-Like Synergy ===")
    print(syn_df.to_string(index=False))

    # 3. Export Top Analog + Combo Steered Consensus Genes for Reactome & STRING
    top3_analogs = sar.sort_values("steer_z", ascending=False).groupby("family").head(1)["label"].tolist()
    s2_recs = {
        r["label"]: r
        for r in [json.loads(l) for l in open(RES_DIR / "study2_predictions.jsonl") if l.strip()]
        if r["stage"] == "S2_SAR"
    }
    up_genes = sorted({g for nm in top3_analogs if nm in s2_recs for g in s2_recs[nm]["up_genes"]})
    dn_genes = sorted({g for nm in top3_analogs if nm in s2_recs for g in s2_recs[nm]["down_genes"]})
    up_file = RES_DIR / "study2_top_analogs_up.txt"
    dn_file = RES_DIR / "study2_top_analogs_dn.txt"
    up_file.write_text("\n".join(up_genes))
    dn_file.write_text("\n".join(dn_genes))

    subprocess.run([UV_BIN, "run", str(REACTOME_SCRIPT), "analyze", "--file", str(up_file), "--fdr", "0.05", "--output", str(RES_DIR / "study2_reactome_up.json")], check=False)
    subprocess.run([UV_BIN, "run", str(REACTOME_SCRIPT), "analyze", "--file", str(dn_file), "--fdr", "0.05", "--output", str(RES_DIR / "study2_reactome_dn.json")], check=False)
    if up_genes:
        subprocess.run([UV_BIN, "run", str(STRING_SCRIPT), "enrichment", "--identifiers", *up_genes[:60], "--species", "9606", "--output", str(RES_DIR / "study2_string_up_enrichment.tsv")], check=False)

    for fn in ("study2_reactome_up.json", "study2_reactome_dn.json"):
        p = RES_DIR / fn
        if p.exists():
            pws = json.loads(p.read_text()).get("pathways", [])
            print(f"\n=== {fn}: {len(pws)} sig pathways (FDR<0.05) ===")
            for pw in pws[:8]:
                ent = pw.get("entities", {})
                print(f"  {pw.get('stId')}: {pw.get('name')[:60]:60s} | fdr={ent.get('fdr',1):.2e} | {ent.get('found')}/{ent.get('total')}")


if __name__ == "__main__":
    main()
