# Protocol 2: Targeted Transcriptional Steering for Osteogenesis Imperfecta (Chaperone, ECM Maturation & Osteo-Immune Engineering)

**Project Root:** `/Users/garrettgloeb/.gemini/antigravity/scratch/cellgemma-studies`  
**Author / Investigator:** Garrett M. Gloeb, University of Nebraska Medical Center  
**Foundation Model:** `google/cellgemma-e4b` (Apache 2.0, Gemma 4 E4B backbone)

---

## 1. Scientific Rationale & Cross-Field Hypothesis

Inspired by Google DeepMind's CellGemma virtual surfaceome engineering workflow (which screened ~15,000 compounds to upregulate `GPNMB` and sensitize solid tumors to CAR-T therapy), **Protocol 2 generalizes targeted transcriptional steering to Osteogenesis Imperfecta (OI)**.

In OI osteoblasts and fibroblasts, therapeutic success requires **simultaneous multi-axis steering**:
1. **Boost ER Procollagen Folding & Quality Control (`UPR_Chaperone_Up`):** Upregulate folding/disulfide/hydroxylation machinery (`P4HB`, `P3H1`, `CRTAP`, `FKBP10`, `PLOD2`, `SERPINH1`, `HSPA5`, `DNAJB9`, `CALR`, `SQSTM1`).
2. **Suppress Maladaptive UPR Apoptosis & Hyper-TGF-$\beta$ Fibrosis (`Stress_Fibrosis_Down`):** Downregulate pro-apoptotic `DDIT3` (CHOP), `PPP1R15A`, and hyperactive `TGFBR1`/`SMAD3`/`SERPINE1`/`CCN2`.
3. **Re-balance Osteo-Immune & Mineralization Programs (`Osteo_Surfaceome_Up`):** Restore `RUNX2`, `SP7`, `ALPL`, `BGLAP`, `TNFRSF11B`/OPG while suppressing `IL6`, `CCL2`, `IL33`, `SFRP1`, and `TNFSF11`/RANKL.

Protocol 2 treats CellGemma as an *in silico* transcriptional compiler—testing chemical scaffolds, **RDKit-generated structural analogs (virtual medicinal chemistry SAR)**, and **drug + CRISPR / dual-drug combinations** to maximize a composite **OI Steering Index**.

---

## 2. Environment & Prerequisites

- Reuse the verified `.venv` (`torch` MPS with `attn_implementation="eager"` and `dtype=torch.bfloat16`, `transformers`, `safetensors`, `huggingface_hub`, `rdkit`, `scipy`, `pandas`, `matplotlib`, `seaborn`) and `scripts/cellgemma_oi_core.py`.
- Ensure empirical baselines from `GSE163812` (`WT` and `425S` OI patient fibroblasts) and `data/oi_drug_library.csv` (PubChem-verified SMILES) exist; if not, run `scripts/prepare_geo_oi.py` and `scripts/build_oi_drug_library.py`.
- Note on calibration: Because single-cell decoders emit a shared baseline-fibroblast perturbation shift (`+VEGFA`, `-RPL/RPS`), evaluate both raw module shifts and mean-centered perturbation-specific residuals ($\tilde{r}_i = r_i - \bar{r}_{\text{cohort}}$) when ranking analogs and combinations.
- Install `uv` and create `.licenses/` files before running `pubchem_api.py`, `chembl_api.py`, `reactome_analysis.py`, or `string_cli.py`.

---

## 3. Step-by-Step Execution Pipeline

### Step 3.1 — Define Multi-Objective OI Steering Index (`OI_SteerScore`)
Using the `GSE163812` empirical `425S` OI baseline (`target_sum=1543.0`, `tahoe` decoder for drugs, `rpe1` for genetic steers):
$$\text{OI\_SteerScore}(x) = w_1 \overline{\Delta}_{\text{Folding/ECM}} + w_2 \overline{\Delta}_{\text{Osteo/Redox}} - w_3 \overline{\Delta}_{\text{TGF}\beta\text{/Fibrosis}} - w_4 \overline{\Delta}_{\text{Apoptotic\_UPR/Inflamm}} - \lambda \, P_{\text{toxicity}}$$
where $P_{\text{toxicity}}$ penalizes undesirable housekeeping/mitochondrial collapse or pro-catabolic gene signatures (calibrated against `Dexamethasone` and cytotoxic anchors).

### Step 3.2 — Stage 1: Single-Agent & Target-Gene Steering Baseline
- Evaluate all curated small molecules (and top genetic targets from Protocol 1) on the `425S` OI patient fibroblast baseline (`temperature=0.0` initial screen + `temperature=0.7` triplicates for top 10).
- Identify **Pareto-optimal agents** that maximize `Folding/ECM + Osteo` without triggering `DDIT3` apoptosis or `IL6` inflammation.

### Step 3.3 — Stage 2: Virtual Medicinal Chemistry (RDKit Analog Enumeration & CellGemma SAR)
Cross-field bridge between **cheminformatics/medicinal chemistry** and **transcriptomic foundation modeling**:
1. Select the top 2–3 Pareto-optimal small-molecule scaffolds from Stage 1 (e.g., best chemical chaperone / hydroxamate / kinase / antifibrotic scaffold).
2. Use **ChEMBL similarity search** (`chembl_api.py similarity --similarity 70`) and **RDKit BRICS / bioisosteric R-group enumeration** (e.g., carboxylic acid $\leftrightarrow$ tetrazole/hydroxamate, halogen/methoxy/pyridyl substitutions obeying Lipinski/Veber & bone-distribution heuristics) to generate 20–30 valid, canonicalized structural analogs.
3. Run CellGemma on all 20–30 analogs (`Drug name`, `Drug SMILES`, `Concentration`) on the **same `425S` OI fibroblast baseline** to map **in silico Structure–Transcriptome Activity Relationships (STAR)** and identify structural modifications that sharpen on-target OI steering while reducing off-target stress.

### Step 3.4 — Stage 3: Combinatorial Multi-Modal Steering (`Drug + Drug` and `Drug + CRISPR`)
CellGemma supports sequential combinatorial prompts (`format_combo_perturbation`). Test pairwise combinations combining orthogonal axes:
- Top ER-folding/chaperone agent + top TGF-$\beta$/SMAD3 suppressor
- Top Wnt/osteogenic agent + top anti-inflammatory/senolytic agent
- Top lead analog + single-gene knockdown (`TGFBR1`, `DDIT3`, or `SFRP1` from `kg_sentences.json`)
Quantify **Bliss-like transcriptional additivity vs. synergy** ($\Delta_{\text{combo}} - (\Delta_A + \Delta_B)$) across the four OI gene modules.

### Step 3.5 — Verification, Reactome/STRING Validation & Packaging
- Verify top steered programs via **Reactome** enrichment and **STRING** network centrality.
- Check synthesizability (RDKit SA score) and ChEMBL bioactivity/safety warnings for lead analogs.
- Produce reproducible scripts (`scripts/run_study2_steering.py`), raw/processed CSVs (`results/study2_*`), publication figures, a complete **LaTeX manuscript** (`manuscript/study2_oi_transcriptional_steering.tex`, Author: Garrett M. Gloeb, University of Nebraska Medical Center), and package into `study2_oi_transcriptional_steering_github.zip`.
