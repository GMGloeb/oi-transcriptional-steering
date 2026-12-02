"""Study 2: Targeted Transcriptional Steering & Virtual Medicinal Chemistry SAR in OI.

Stages:
  --stage 2 : Run CellGemma on 27 ChEMBL + RDKit structural analogs across 3 scaffolds
              (HDACi_Series, ISRIB_Series, CBZ_Series) on the GSE163812 425S OI fibroblast.
  --stage 3 : Run stochastic replicates (T=0.7) for top 3 winning analogs, 4 single-gene CRISPR
              steering anchors directly on 425S OI baseline (TGFBR1, DDIT3, SFRP1, HDAC1),
              and 8 orthogonal Drug+Drug and Analog+CRISPR combinatorial steering runs.
  --stage analyze : Compute Multi-Objective OI Steering Index (raw + mean-centered),
                    scaffold-matched SAR deltas, and Bliss-like combinatorial synergy.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cache_utils import load_cache_npz
from cellgemma_oi_core import (
    CellGemmaLocalRunner,
    format_combo_perturbation,
    format_crispr_perturbation,
    format_drug_perturbation,
)
from study2_stage1_pareto import STEER_MODULES, compute_steering_metrics

BASE = Path("/Users/garrettgloeb/.gemini/antigravity/scratch/cellgemma-studies")
DATA_DIR = BASE / "data"
GEO_DIR = DATA_DIR / "geo_oi"
RES_DIR = BASE / "results"
S1_CACHE = RES_DIR / "study1_lfc_cache"
S2_CKPT = RES_DIR / "study2_predictions.jsonl"
S2_CACHE = RES_DIR / "study2_lfc_cache"
S2_CACHE.mkdir(parents=True, exist_ok=True)

TARGET_SUMS = {"tahoe": 2200.0, "rpe1": 12800.0}


def load_done() -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if S2_CKPT.exists():
        with open(S2_CKPT, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    done[r["run_id"]] = r
    return done


def load_425s_map() -> dict[str, float]:
    df = pd.read_csv(GEO_DIR / "GSE163812_baseline_profiles.csv")
    return dict(zip(df["gene"], df["oi_425s_fibroblast_raw_mean"]))


def run_one(
    runner: CellGemmaLocalRunner,
    done: dict[str, dict[str, Any]],
    run_id: str,
    stage: str,
    kind: str,
    family: str,
    label: str,
    dataset: str,
    oi_map: dict[str, float],
    pert_text: str,
    temperature: float = 0.0,
    seed: int = 42,
    extra: dict[str, Any] | None = None,
) -> None:
    if run_id in done and (S2_CACHE / f"{run_id}.npz").exists():
        print(f"  [SKIP] {run_id}")
        return

    genes, ctrl, base = runner.build_custom_control(dataset, oi_map, target_sum=TARGET_SUMS[dataset])
    res = runner.predict(
        dataset=dataset,
        perturbation_text=pert_text,
        genes=genes,
        ctrl_expr=ctrl,
        baseline=base,
        temperature=temperature,
        max_new_tokens=256,
        seed=seed,
    )
    np.savez_compressed(
        S2_CACHE / f"{run_id}.npz",
        pred_lfc=res["pred_lfc"].astype(np.float32),
        residual_vec=res["residual_vec"].astype(np.float32),
        genes=np.array(genes),
    )
    rec: dict[str, Any] = {
        "run_id": run_id,
        "stage": stage,
        "kind": kind,
        "family": family,
        "label": label,
        "dataset": dataset,
        "temperature": temperature,
        "seed": seed,
        "gen_meta": res["gen_meta"],
        "n_up": len(res["up_genes"]),
        "n_down": len(res["down_genes"]),
        "up_genes": res["up_genes"],
        "down_genes": res["down_genes"],
    }
    if extra:
        rec.update(extra)
    with open(S2_CKPT, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    done[run_id] = rec
    gm = res["gen_meta"]
    print(
        f"  [DONE] {run_id:42s} | {gm['elapsed_s']:5.1f}s ({gm['tok_per_s']:.1f} tok/s) | "
        f"+{len(res['up_genes']):2d}/-{len(res['down_genes']):2d} | top+={res['up_genes'][:4]} top-={res['down_genes'][:4]}"
    )


def run_stage_2(runner: CellGemmaLocalRunner, done: dict[str, dict[str, Any]]) -> None:
    print("\n=== STUDY 2 STAGE 2: 27-Analog Virtual SAR Screen on OI 425S Fibroblast ===")
    oi_map = load_425s_map()
    analogs = pd.read_csv(DATA_DIR / "study2_analog_library.csv")
    for _, row in analogs.iterrows():
        name = str(row["analog_name"])
        pert = format_drug_perturbation(name, str(row["canonical_smiles"]), float(row["concentration_um"]))
        run_one(
            runner, done,
            run_id=f"S2_analog_{name}",
            stage="S2_SAR",
            kind="analog",
            family=str(row["scaffold_family"]),
            label=name,
            dataset="tahoe",
            oi_map=oi_map,
            pert_text=pert,
            temperature=0.0,
            seed=42,
            extra={
                "source_origin": str(row["source_origin"]),
                "modification": str(row["modification"]),
                "sa_score": float(row["sa_score"]),
                "mw": float(row["mw"]),
                "clogp": float(row["clogp"]),
                "tpsa": float(row["tpsa"]),
            },
        )


def analyze() -> pd.DataFrame:
    """Combine Study 1 baseline parents + Study 2 analogs/combos into unified SAR and Synergy tables."""
    # Load Study 1 Stage B cached residual vectors for cohort mean & parent baselines
    s1_recs = []
    seen1 = set()
    with open(RES_DIR / "study1_predictions.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r["stage"] == "B" and r["run_id"] not in seen1:
                    seen1.add(r["run_id"])
                    s1_recs.append(r)

    s1_vecs = {}
    tahoe_genes = None
    for r in s1_recs:
        arr = load_cache_npz(S1_CACHE / f"{r['run_id']}.npz")
        tahoe_genes = arr["genes"].tolist()
        s1_vecs[r["label"]] = arr["residual_vec"].astype(np.float64)
    g2i_t = {g: i for i, g in enumerate(tahoe_genes)}
    tahoe_cohort_mean = np.mean(list(s1_vecs.values()), axis=0)

    # Load all Study 2 records
    done = load_done()
    rows = []

    # Include key parent drugs from Study 1 for direct comparison
    parent_map = {
        "Panobinostat": ("HDACi_Series", "Parent_Drug"),
        "Vorinostat": ("HDACi_Series", "Parent_Drug"),
        "Entinostat": ("HDACi_Series", "Parent_Comparator"),
        "ISRIB": ("ISRIB_Series", "Parent_Drug"),
        "Carbamazepine": ("CBZ_Series", "Parent_Drug"),
        "Losartan": ("Combination_Partner", "Parent_Drug"),
        "Galunisertib": ("Combination_Partner", "Parent_Drug"),
        "Nintedanib": ("Combination_Partner", "Parent_Drug"),
        "4-Phenylbutyrate": ("Benchmark_Control", "Parent_Drug"),
        "Ceapin-A7": ("Negative_Control", "Parent_Drug"),
    }
    for pname, (fam, kind) in parent_map.items():
        v_raw = s1_vecs[pname]
        v_cent = v_raw - tahoe_cohort_mean
        mr = compute_steering_metrics(v_raw, g2i_t)
        mc = compute_steering_metrics(v_cent, g2i_t)
        rows.append({
            "run_id": f"S1_parent_{pname}",
            "stage": "S1_Parent",
            "kind": kind,
            "family": fam,
            "label": pname,
            "dataset": "tahoe",
            "temperature": 0.0,
            "seed": 42,
            **{k: round(v, 5) if isinstance(v, float) else v for k, v in mr.items()},
            "cent_steer_score": round(mc["raw_steer_score"], 5),
            "cent_Folding_ECM": round(mc["Folding_ECM_Up"], 5),
            "cent_Osteo_Redox": round(mc["Osteo_Redox_Up"], 5),
            "cent_TGFb_Fibrosis": round(mc["TGFb_Fibrosis_Axis"], 5),
            "cent_Apoptotic_Inflamm": round(mc["Apoptotic_Inflamm_Axis"], 5),
        })

    # Add Study 2 runs
    for rid, r in done.items():
        arr = load_cache_npz(S2_CACHE / f"{rid}.npz")
        gl = arr["genes"].tolist()
        g2i = {g: i for i, g in enumerate(gl)}
        v_raw = arr["residual_vec"].astype(np.float64)
        if r["dataset"] == "tahoe":
            v_cent = v_raw - tahoe_cohort_mean
        else:
            v_cent = v_raw.copy()
        mr = compute_steering_metrics(v_raw, g2i)
        mc = compute_steering_metrics(v_cent, g2i)
        rows.append({
            "run_id": rid,
            "stage": r["stage"],
            "kind": r["kind"],
            "family": r["family"],
            "label": r["label"],
            "dataset": r["dataset"],
            "temperature": r["temperature"],
            "seed": r["seed"],
            **{k: round(v, 5) if isinstance(v, float) else v for k, v in mr.items()},
            "cent_steer_score": round(mc["raw_steer_score"], 5),
            "cent_Folding_ECM": round(mc["Folding_ECM_Up"], 5),
            "cent_Osteo_Redox": round(mc["Osteo_Redox_Up"], 5),
            "cent_TGFb_Fibrosis": round(mc["TGFb_Fibrosis_Axis"], 5),
            "cent_Apoptotic_Inflamm": round(mc["Apoptotic_Inflamm_Axis"], 5),
        })

    df = pd.DataFrame(rows)
    # Standardize steer_z relative to the 47 baseline Study 1 Stage B distribution for consistent scale
    s1_base = pd.read_csv(RES_DIR / "study2_stage1_pareto_baseline.csv")
    raw_mu, raw_sd = s1_base["raw_steer_score"].mean(), s1_base["raw_steer_score"].std()
    cent_mu, cent_sd = s1_base["cent_steer_score"].mean(), s1_base["cent_steer_score"].std()
    df["steer_z"] = (((df["raw_steer_score"] - raw_mu) / raw_sd) + ((df["cent_steer_score"] - cent_mu) / cent_sd)) / 2.0
    df["steer_z"] = df["steer_z"].round(4)

    # Merge analog metadata where applicable
    analogs_meta = pd.read_csv(DATA_DIR / "study2_analog_library.csv")
    df = df.merge(
        analogs_meta[["analog_name", "source_origin", "modification", "sa_score", "mw", "clogp", "tpsa"]],
        left_on="label",
        right_on="analog_name",
        how="left",
    ).drop(columns=["analog_name"])

    df.to_csv(RES_DIR / "study2_sar_and_combos.csv", index=False)

    sar = df[df["stage"].isin(["S1_Parent", "S2_SAR"])].sort_values(["family", "steer_z"], ascending=[True, False])
    print("\n=== Study 2 Virtual SAR Results by Scaffold Family ===")
    print(sar[["family", "label", "steer_z", "raw_steer_score", "Folding_ECM_Up", "Osteo_Redox_Up", "TGFb_Fibrosis_Axis", "Apoptotic_Inflamm_Axis", "sa_score"]].to_string(index=False))

    s3 = df[df["stage"] == "S3_Combo"]
    if len(s3) > 0:
        print("\n=== Study 2 Stage 3 Replicates, CRISPR & Combinatorial Steering ===")
        print(s3[["run_id", "kind", "label", "steer_z", "raw_steer_score", "Folding_ECM_Up", "Osteo_Redox_Up", "TGFb_Fibrosis_Axis", "Apoptotic_Inflamm_Axis"]].to_string(index=False))

    return df


def run_stage_3(runner: CellGemmaLocalRunner, done: dict[str, dict[str, Any]]) -> None:
    print("\n=== STUDY 2 STAGE 3: Replicate Confirmation, 425S CRISPR Anchors & Combinatorial Steering ===")
    df = analyze()
    sar = df[df["stage"] == "S2_SAR"]
    drugs_s1 = pd.read_csv(DATA_DIR / "oi_drug_library.csv").set_index("drug_name")
    analogs_df = pd.read_csv(DATA_DIR / "study2_analog_library.csv").set_index("analog_name")
    oi_map = load_425s_map()

    # Select top analog from each of the 3 scaffold families
    top_hdac = sar[sar["family"] == "HDACi_Series"].sort_values("steer_z", ascending=False).iloc[0]["label"]
    top_isrib = sar[sar["family"] == "ISRIB_Series"].sort_values("steer_z", ascending=False).iloc[0]["label"]
    top_cbz = sar[sar["family"] == "CBZ_Series"].sort_values("steer_z", ascending=False).iloc[0]["label"]
    print(f"Selected top analogs: HDACi={top_hdac}, ISRIB={top_isrib}, CBZ={top_cbz}")

    # 1. Stochastic T=0.7 replicates (2 seeds each) for top 3 analogs
    for aname in (top_hdac, top_isrib, top_cbz):
        row = analogs_df.loc[aname]
        pert = format_drug_perturbation(aname, str(row["canonical_smiles"]), float(row["concentration_um"]))
        for seed in (101, 202):
            run_one(
                runner, done,
                run_id=f"S3_rep_{aname}_s{seed}",
                stage="S3_Combo",
                kind="analog_replicate",
                family=str(row["scaffold_family"]),
                label=aname,
                dataset="tahoe",
                oi_map=oi_map,
                pert_text=pert,
                temperature=0.7,
                seed=seed,
            )

    # 2. Single-gene CRISPR anchors directly on OI 425S fibroblast (rpe1 decoder)
    for g in ("TGFBR1", "DDIT3", "SFRP1", "HDAC1"):
        pert = format_crispr_perturbation(g, runner.kg)
        run_one(
            runner, done,
            run_id=f"S3_crispr_{g}_425s",
            stage="S3_Combo",
            kind="crispr_425s",
            family="Genetic_Steer",
            label=f"KD_{g}",
            dataset="rpe1",
            oi_map=oi_map,
            pert_text=pert,
            temperature=0.0,
            seed=42,
        )

    # 3. Orthogonal Drug + Drug and Analog + CRISPR combinations on OI 425S fibroblast
    def _drug_block(name: str) -> str:
        if name in analogs_df.index:
            r = analogs_df.loc[name]
            return format_drug_perturbation(name, str(r["canonical_smiles"]), float(r["concentration_um"]))
        r = drugs_s1.loc[name]
        return format_drug_perturbation(name, str(r["canonical_smiles"]), float(r["concentration_um"]))

    drug_combos = [
        (f"Combo_{top_hdac}_plus_Losartan", top_hdac, "Losartan"),
        (f"Combo_{top_hdac}_plus_Galunisertib", top_hdac, "Galunisertib"),
        (f"Combo_{top_hdac}_plus_{top_isrib}", top_hdac, top_isrib),
        (f"Combo_{top_isrib}_plus_{top_cbz}", top_isrib, top_cbz),
        ("Combo_ISRIB_plus_Carbamazepine", "ISRIB", "Carbamazepine"),
    ]
    for cid, d1, d2 in drug_combos:
        pert = format_combo_perturbation([_drug_block(d1), _drug_block(d2)])
        run_one(
            runner, done,
            run_id=f"S3_{cid}",
            stage="S3_Combo",
            kind="drug_drug_combo",
            family="Combination",
            label=f"{d1} + {d2}",
            dataset="tahoe",
            oi_map=oi_map,
            pert_text=pert,
            temperature=0.0,
            seed=42,
        )

    # Multi-modal Drug + CRISPR combinations (tahoe decoder)
    for g in ("TGFBR1", "DDIT3", "SFRP1"):
        pert = format_combo_perturbation([
            _drug_block(top_hdac),
            format_crispr_perturbation(g, runner.kg),
        ])
        run_one(
            runner, done,
            run_id=f"S3_MultiModal_{top_hdac}_plus_KD_{g}",
            stage="S3_Combo",
            kind="drug_crispr_combo",
            family="MultiModal_Combo",
            label=f"{top_hdac} + KD_{g}",
            dataset="tahoe",
            oi_map=oi_map,
            pert_text=pert,
            temperature=0.0,
            seed=42,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["2", "3", "all", "analyze"], required=True)
    args = parser.parse_args()

    if args.stage == "analyze":
        analyze()
        return

    done = load_done()
    t0 = time.perf_counter()
    runner = CellGemmaLocalRunner(load_llm=True)
    print(f"CellGemma ready on {runner.device} ({runner.dtype}) in {time.perf_counter() - t0:.2f}s")

    if args.stage in ("2", "all"):
        run_stage_2(runner, done)
        analyze()
    if args.stage in ("3", "all"):
        run_stage_3(runner, done)
        analyze()


if __name__ == "__main__":
    main()
