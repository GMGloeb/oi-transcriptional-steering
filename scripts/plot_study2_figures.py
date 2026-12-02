"""Generate publication-quality figures for Study 2 (Targeted Transcriptional Steering & Virtual SAR).

Produces 4 multi-panel figures in manuscript/figures/ (PNG 300 DPI and PDF):
  s2_fig1_pareto_frontier.png/.pdf : Stage 1 Pareto Frontier (Pro-Folding/Osteo vs Anti-TGFb/Stress)
  s2_fig2_virtual_sar_landscape.png/.pdf : 27-Analog Virtual SAR across HDACi, ISRIB, and CBZ series
  s2_fig3_star_physicochemical.png/.pdf : Structure-Transcriptome Activity vs SA_Score, cLogP, TPSA
  s2_fig4_combinatorial_synergy.png/.pdf : Replicate stability, Single-Gene CRISPR & Bliss Synergy
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

BASE = Path("/Users/garrettgloeb/.gemini/antigravity/scratch/cellgemma-studies")
RES_DIR = BASE / "results"
FIG_DIR = BASE / "manuscript" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
})

FAM_COLORS = {
    "HDACi_Series": "#e7298a",
    "ISRIB_Series": "#1b9e77",
    "CBZ_Series": "#7570b3",
    "Combination_Partner": "#d95f02",
    "Benchmark_Control": "#386cb0",
    "Negative_Control": "#7f8c8d",
}


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{name}.pdf")
    plt.close(fig)
    print(f"Saved {name}.png / .pdf")


def fig1_pareto() -> None:
    df = pd.read_csv(RES_DIR / "study2_stage1_pareto_baseline.csv")
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Pareto plane (Centered Pro-Anabolic vs Anti-Catabolic)
    ax = axes[0]
    classes = df["cross_field_class"].unique()
    pal = sns.color_palette("Set2", len(classes))
    cmap = dict(zip(classes, pal))
    for cls, grp in df.groupby("cross_field_class"):
        ax.scatter(
            grp["pro_anabolic_cent"],
            grp["anti_catabolic_cent"],
            s=58,
            color=cmap[cls],
            label=cls.replace("_", " "),
            alpha=0.88,
            edgecolors="white",
            linewidths=0.6,
        )
    ax.axhline(0, color="gray", lw=0.7, ls="--")
    ax.axvline(0, color="gray", lw=0.7, ls="--")

    label_targets = {
        "Panobinostat": (-50, -14),
        "Bortezomib": (6, 4),
        "Bardoxolone methyl": (-90, 8),
        "Vorinostat": (8, -12),
        "ISRIB": (8, 7),
        "Entinostat": (-12, 10),
        "Carbamazepine": (-60, -15),
        "Raloxifene": (7, 5),
        "4-Phenylbutyrate": (6, -10),
        "Ceapin-A7": (6, 5),
        "Losartan": (-40, -12),
    }
    df_i = df.set_index("drug_name")
    for nm, (dx, dy) in label_targets.items():
        if nm in df_i.index:
            r = df_i.loc[nm]
            ax.annotate(
                nm,
                xy=(r["pro_anabolic_cent"], r["anti_catabolic_cent"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.5,
                fontweight="bold",
                arrowprops={"arrowstyle": "-", "color": "#7f8c8d", "lw": 0.6},
            )
    ax.set_xlabel("Centered Pro-Folding & Osteo/Redox Steering")
    ax.set_ylabel("Centered Anti-TGFb & Anti-Apoptotic Steering")
    ax.set_title("A. Multi-Objective OI Steering Pareto Plane (47 Drugs)")
    ax.legend(fontsize=7.5, frameon=True, loc="lower left")

    # Panel B: Top 18 Steering Z-Scores
    ax = axes[1]
    top18 = df.head(18).iloc[::-1]
    colors = [cmap[c] for c in top18["cross_field_class"]]
    ax.barh(top18["drug_name"], top18["steer_z"], color=colors, alpha=0.9)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Composite OI Steering Z-Score (Raw + Centered)")
    ax.set_title("B. Top 18 Single-Agent OI Steering Scaffolds")
    ax.tick_params(axis="y", labelsize=8)

    fig.tight_layout()
    save_fig(fig, "s2_fig1_pareto_frontier")


def fig2_virtual_sar(df: pd.DataFrame) -> None:
    sar = df[df["stage"].isin(["S1_Parent", "S2_SAR"]) & df["family"].isin(["HDACi_Series", "ISRIB_Series", "CBZ_Series"])].copy()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.5))

    for ax, fam, title in zip(
        axes,
        ["HDACi_Series", "ISRIB_Series", "CBZ_Series"],
        ["A. HDACi Warhead & Cap SAR", "B. ISRIB Bis-Glycolamide SAR", "C. Carbamazepine Dibenzazepine SAR"],
    ):
        sub = sar[sar["family"] == fam].sort_values("steer_z", ascending=True)
        bar_cols = ["#2c3e50" if s == "S1_Parent" else FAM_COLORS[fam] for s in sub["stage"]]
        ax.barh(sub["label"], sub["steer_z"], color=bar_cols, alpha=0.88)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("OI Steering Z-Score")
        ax.set_title(title)
        ax.tick_params(axis="y", labelsize=7.5)
        leg = [
            plt.Rectangle((0, 0), 1, 1, color="#2c3e50", label="Parent Drug"),
            plt.Rectangle((0, 0), 1, 1, color=FAM_COLORS[fam], label="ChEMBL / RDKit Analog"),
        ]
        leg_loc = "upper left" if fam == "ISRIB_Series" else "lower right"
        ax.legend(handles=leg, frameon=False, fontsize=7.5, loc=leg_loc)

    fig.tight_layout()
    save_fig(fig, "s2_fig2_virtual_sar_landscape")


def fig3_star_physicochemical(df: pd.DataFrame) -> None:
    sar = df[df["stage"] == "S2_SAR"].dropna(subset=["sa_score"]).copy()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    for ax, xcol, xlabel, title in [
        (axes[0], "sa_score", "RDKit Synthetic Accessibility (SA Score, lower = easier)", "A. Steering vs. Synthetic Accessibility"),
        (axes[1], "clogp", "Calculated Lipophilicity (cLogP)", "B. Steering vs. Lipophilicity"),
        (axes[2], "tpsa", "Topological Polar Surface Area (TPSA, Å²)", "C. Steering vs. Polar Surface Area"),
    ]:
        for fam, grp in sar.groupby("family"):
            ax.scatter(
                grp[xcol],
                grp["steer_z"],
                s=58,
                color=FAM_COLORS.get(fam, "#7f8c8d"),
                label=fam.replace("_", " "),
                alpha=0.9,
                edgecolors="white",
                linewidths=0.6,
            )
        ax.axhline(0, color="gray", lw=0.7, ls="--")
        ax.set_ylim(-1.35, 3.15)
        top_hits = sar.sort_values("steer_z", ascending=False).groupby("family").head(2)
        offsets = {
            "Pano_Meta_CHEMBL4117802": (8, -8),
            "Pano_Acid_CHEMBL3527526": (-55, -14),
            "CBZ_Hydroxamate_RDKit": (8, 8),
            "CBZ_2OH_CHEMBL3103396": (-55, -14),
            "ISRIB_Pyridyl_RDKit": (8, -12),
            "ISRIB_DiOMe_RDKit": (-55, 10),
        }
        short_names = {
            "Pano_Meta_CHEMBL4117802": "Pano_Meta",
            "Pano_Acid_CHEMBL3527526": "Pano_Acid",
            "CBZ_Hydroxamate_RDKit": "CBZ_Hydroxamate",
            "CBZ_2OH_CHEMBL3103396": "CBZ_2OH",
            "ISRIB_Pyridyl_RDKit": "ISRIB_Pyridyl",
            "ISRIB_DiOMe_RDKit": "ISRIB_DiOMe",
        }
        for _, r in top_hits.iterrows():
            lbl = r["label"]
            dx, dy = offsets.get(lbl, (6, 6))
            ax.annotate(
                short_names.get(lbl, lbl.replace("_RDKit", "").replace("_Clinical", "")),
                xy=(r[xcol], r["steer_z"]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7,
                fontweight="bold",
                arrowprops=dict(arrowstyle="-", lw=0.5, color="#555555", shrinkA=0, shrinkB=2),
            )
        ax.set_xlabel(xlabel)
        ax.set_ylabel("OI Steering Z-Score")
        ax.set_title(title)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")

    fig.tight_layout()
    save_fig(fig, "s2_fig3_star_physicochemical")


def fig4_combinatorial_synergy(df: pd.DataFrame) -> None:
    s3 = df[df["stage"] == "S3_Combo"].copy()
    if len(s3) == 0:
        print("No Stage 3 rows; skipping s2_fig4.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0))

    # Panel A: Replicate stability of top 3 winning analogs
    ax = axes[0]
    reps = s3[s3["kind"] == "analog_replicate"]
    leads = reps["label"].unique().tolist()
    sar = df[df["stage"] == "S2_SAR"].set_index("label")
    det_vals, rep_means, rep_stds = [], [], []
    for l in leads:
        det_vals.append(float(sar.loc[l, "steer_z"]))
        rv = reps.loc[reps["label"] == l, "steer_z"].values
        rep_means.append(float(np.mean(rv)))
        rep_stds.append(float(np.std(rv)))
    x = np.arange(len(leads))
    ax.bar(x - 0.18, det_vals, width=0.35, label="Deterministic (T=0.0)", color="#386cb0")
    ax.bar(x + 0.18, rep_means, yerr=rep_stds, width=0.35, capsize=3, label="Sampled (T=0.7, n=2)", color="#1b9e77")
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels([l.replace("_RDKit", "").replace("_Clinical", "") for l in leads], rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("OI Steering Z-Score")
    ax.set_title("A. Top Analog Reproducibility")
    ax.legend(frameon=False, fontsize=8)

    # Panel B: Single-gene CRISPR anchors on 425S vs Multi-modal & Drug+Drug combos
    ax = axes[1]
    combos = s3[s3["kind"].isin(["crispr_425s", "drug_drug_combo", "drug_crispr_combo"])].sort_values("steer_z", ascending=True)
    col_map = {"crispr_425s": "#386cb0", "drug_drug_combo": "#e7298a", "drug_crispr_combo": "#d95f02"}
    ax.barh(combos["label"], combos["steer_z"], color=[col_map[k] for k in combos["kind"]], alpha=0.9)
    ax.axvline(0, color="black", lw=0.7)
    ax.set_xlim(-3.2, 2.65)
    ax.set_xlabel("OI Steering Z-Score")
    ax.set_title("B. 425S CRISPR, Drug+Drug & Multi-Modal Combos")
    ax.tick_params(axis="y", labelsize=7.5)
    leg_b = [
        plt.Rectangle((0, 0), 1, 1, color="#386cb0", label="Single CRISPR (425S)"),
        plt.Rectangle((0, 0), 1, 1, color="#e7298a", label="Drug + Drug Combo"),
        plt.Rectangle((0, 0), 1, 1, color="#d95f02", label="Analog + CRISPR Combo"),
    ]
    ax.legend(handles=leg_b, frameon=False, fontsize=7.5, loc="upper left")

    # Panel C: Module breakdown across combos
    ax = axes[2]
    mod_cols = ["Folding_ECM_Up", "Osteo_Redox_Up", "TGFb_Fibrosis_Axis", "Apoptotic_Inflamm_Axis"]
    hm = combos.set_index("label")[mod_cols]
    hm.columns = ["Folding/ECM", "Osteo/Redox", "TGFb/Fibrosis", "Apoptotic/Inflamm"]
    sns.heatmap(hm, cmap="PiYG", center=0.0, annot=True, fmt=".3f", annot_kws={"size": 7}, ax=ax, cbar_kws={"label": "Mean Residual Delta"})
    ax.set_title("C. Module Steering Across Combinations")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=25, labelsize=8)
    ax.tick_params(axis="y", labelsize=7.5)

    fig.tight_layout()
    save_fig(fig, "s2_fig4_combinatorial_synergy")


def main() -> None:
    fig1_pareto()
    df = pd.read_csv(RES_DIR / "study2_sar_and_combos.csv")
    fig2_virtual_sar(df)
    fig3_star_physicochemical(df)
    fig4_combinatorial_synergy(df)


if __name__ == "__main__":
    main()
