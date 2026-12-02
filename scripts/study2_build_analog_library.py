"""Study 2 Stage 2: Build a 27-compound ChEMBL + RDKit Virtual Medicinal Chemistry Analog Library
spanning three orthogonal OI steering scaffolds:
  1. HDACi Hydroxamate/Warhead Series (Panobinostat / Vorinostat scaffold)
  2. Integrated Stress Response Series (ISRIB bis-glycolamide scaffold)
  3. Dibenzazepine ER-Chaperone Series (Carbamazepine scaffold)

All SMILES are canonicalized with RDKit and scored with RDKit SA_Score & physicochemical descriptors.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import RDConfig

sys.path.insert(0, os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer  # type: ignore

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cellgemma_oi_core import canonicalize_smiles

BASE = Path("/Users/garrettgloeb/.gemini/antigravity/scratch/cellgemma-studies")

# (analog_name, scaffold_family, source_origin, mod_description, raw_smiles, conc_um)
ANALOGS = [
    # --- 1. HDACi Hydroxamate / Warhead SAR (9 analogs, 0.5 uM) ---
    ("Pano_Acid_CHEMBL3527526", "HDACi_Series", "ChEMBL3527526", "Warhead swap: hydroxamate -> carboxylic acid (Zn-binding ablation)", "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)O)cc1", 0.5),
    ("Pano_Amide_CHEMBL3527525", "HDACi_Series", "ChEMBL3527525", "Warhead swap: hydroxamate -> primary amide", "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(N)=O)cc1", 0.5),
    ("Pano_Hydrazide_CHEMBL4597357", "HDACi_Series", "ChEMBL4597357", "Warhead swap: hydroxamate -> dimethylhydrazide", "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NN(C)C)cc1", 0.5),
    ("Pano_Meta_CHEMBL4117802", "HDACi_Series", "ChEMBL4117802", "Regioisomer: para -> meta cinnamohydroxamate", "Cc1[nH]c2ccccc2c1CCNCc1cccc(/C=C/C(=O)NO)c1", 0.5),
    ("Pano_5F_Indole_RDKit", "HDACi_Series", "RDKit_Design", "Cap fluorination: 5-fluoro-indole Panobinostat", "Cc1[nH]c2ccc(F)cc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1", 0.5),
    ("Pano_DesMe_Indole_RDKit", "HDACi_Series", "RDKit_Design", "Cap demethylation: 2-H-indole Panobinostat", "O=C(/C=C/c1ccc(CNCCc2c[nH]c3ccccc23)cc1)NO", 0.5),
    ("Pano_Benzamide_Hybrid_RDKit", "HDACi_Series", "RDKit_Design", "Class-I HDAC warhead hybrid: ortho-aminoanilide Panobinostat", "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)Nc2ccccc2N)cc1", 0.5),
    ("Vori_Biphenyl_CHEMBL512644", "HDACi_Series", "ChEMBL512644", "Cap expansion: phenyl -> biphenyl Vorinostat", "O=C(CCCCCCC(=O)Nc1ccc(-c2ccccc2)cc1)NO", 1.0),
    ("Vori_C6_CHEMBL185013", "HDACi_Series", "ChEMBL185013", "Linker shortening: C7 -> C6 suberanilohydroxamic acid", "O=C(CCCCCC(=O)Nc1ccccc1)NO", 1.0),

    # --- 2. ISRIB Bis-Glycolamide SAR (9 analogs, 0.5 uM) ---
    ("ISRIB_DiFluoro_RDKit", "ISRIB_Series", "RDKit_Design", "Halogen bioisostere: 4-Cl -> 4-F symmetrical ISRIB", "O=C(COc1ccc(F)cc1)N[C@H]1CC[C@H](NC(=O)COc2ccc(F)cc2)CC1", 0.5),
    ("ISRIB_DiCF3_RDKit", "ISRIB_Series", "RDKit_Design", "Lipophilic EWG: 4-Cl -> 4-CF3 symmetrical ISRIB", "O=C(COc1ccc(C(F)(F)F)cc1)N[C@H]1CC[C@H](NC(=O)COc2ccc(C(F)(F)F)cc2)CC1", 0.5),
    ("ISRIB_DiOMe_RDKit", "ISRIB_Series", "RDKit_Design", "EDG swap: 4-Cl -> 4-OCH3 symmetrical ISRIB", "COc1ccc(OCC(=O)N[C@H]2CC[C@H](NC(=O)COc3ccc(OC)cc3)CC2)cc1", 0.5),
    ("ISRIB_DiCN_RDKit", "ISRIB_Series", "RDKit_Design", "Polar EWG: 4-Cl -> 4-CN symmetrical ISRIB", "N#Cc1ccc(OCC(=O)N[C@H]2CC[C@H](NC(=O)COc3ccc(C#N)cc3)CC2)cc1", 0.5),
    ("ISRIB_Asym_Cl_F_RDKit", "ISRIB_Series", "RDKit_Design", "Asymmetric aryl: 4-Cl / 4-F ISRIB", "O=C(COc1ccc(Cl)cc1)N[C@H]1CC[C@H](NC(=O)COc2ccc(F)cc2)CC1", 0.5),
    ("ISRIB_Pyridyl_RDKit", "ISRIB_Series", "RDKit_Design", "Heteroaryl core: 5-chloropyridin-2-yloxy ISRIB", "O=C(COc1ccc(Cl)cn1)N[C@H]1CC[C@H](NC(=O)COc2ccc(Cl)cn2)CC1", 0.5),
    ("ISRIB_Piperidine_CHEMBL5573833", "ISRIB_Series", "ChEMBL5573833", "Core scaffold hop: 4-aminopiperidine amide ISRIB", "O=C(COc1ccc(Cl)cc1)NC1CCN(C(=O)COc2ccc(Cl)cc2)CC1", 0.5),
    ("ISRIB_Hydrazide_CHEMBL5946942", "ISRIB_Series", "ChEMBL5946942", "Core spacer extension: aminopiperidine hydrazide", "O=C(COc1ccc(Cl)cc1)NC1CCN(NC(=O)COc2ccc(Cl)cc2)CC1", 0.5),
    ("ISRIB_Truncated_CHEMBL1710054", "ISRIB_Series", "ChEMBL1710054", "Monomeric control: truncated cyclopropyl half-ISRIB", "O=C(COc1ccc(Cl)cc1)NC1CC1", 0.5),

    # --- 3. Carbamazepine Dibenzazepine ER-Chaperone SAR (9 analogs, 25.0 uM) ---
    ("CBZ_Oxcarbazepine_Clinical", "CBZ_Series", "Clinical_Analog", "10-keto analog (Oxcarbazepine; reduced epoxide formation)", "NC(=O)N1c2ccccc2CC(=O)c2ccccc21", 25.0),
    ("CBZ_Eslicarbazepine_Clinical", "CBZ_Series", "Clinical_Metabolite", "10-hydroxy metabolite ((S)-Licarbazepine)", "NC(=O)N1c2ccccc2C[C@H](O)c2ccccc21", 25.0),
    ("CBZ_2OH_CHEMBL3103396", "CBZ_Series", "ChEMBL3103396", "Aryl hydroxylation: 2-hydroxy-carbamazepine", "NC(=O)N1c2ccccc2C=Cc2cc(O)ccc21", 25.0),
    ("CBZ_3OH_CHEMBL3103395", "CBZ_Series", "ChEMBL3103395", "Aryl hydroxylation: 3-hydroxy-carbamazepine", "NC(=O)N1c2ccccc2C=Cc2ccc(O)cc21", 25.0),
    ("CBZ_3F_CHEMBL3103389", "CBZ_Series", "ChEMBL3103389", "Aryl fluorination: 3-fluoro-carbamazepine", "NC(=O)N1c2ccccc2C=Cc2ccc(F)cc21", 25.0),
    ("CBZ_2Cl_CHEMBL2177627", "CBZ_Series", "ChEMBL2177627", "Aryl chlorination: 2-chloro-carbamazepine", "NC(=O)N1c2ccccc2C=Cc2cc(Cl)ccc21", 25.0),
    ("CBZ_2Me_CHEMBL3103388", "CBZ_Series", "ChEMBL3103388", "Aryl methylation: 2-methyl-carbamazepine", "Cc1ccc2c(c1)N(C(N)=O)c1ccccc1C=C2", 25.0),
    ("CBZ_Dihydro_RDKit", "CBZ_Series", "RDKit_Design", "Bridge saturation: 10,11-dihydro-carbamazepine", "NC(=O)N1c2ccccc2CCc2ccccc21", 25.0),
    ("CBZ_Hydroxamate_RDKit", "CBZ_Series", "RDKit_Design", "Urea -> N-hydroxyurea bioisostere on Carbamazepine", "O=C(NO)N1c2ccccc2C=Cc2ccccc21", 25.0),
]


def main() -> None:
    rows = []
    seen_smiles = set()
    for name, fam, src, desc, raw_smi, conc in ANALOGS:
        canon, props = canonicalize_smiles(raw_smi)
        mol = Chem.MolFromSmiles(canon)
        sa = float(sascorer.calculateScore(mol))
        assert canon not in seen_smiles, f"Duplicate canonical SMILES for {name}"
        seen_smiles.add(canon)
        assert len(canon) <= 200, f"SMILES too long for {name}"
        rows.append({
            "analog_name": name,
            "scaffold_family": fam,
            "source_origin": src,
            "modification": desc,
            "canonical_smiles": canon,
            "concentration_um": conc,
            "sa_score": round(sa, 3),
            **props,
        })
        print(f"  {name:32s} | {fam:13s} | MW={props['mw']:6.1f} | cLogP={props['clogp']:5.2f} | TPSA={props['tpsa']:5.1f} | SA={sa:.2f}")

    df = pd.DataFrame(rows)
    out = BASE / "data" / "study2_analog_library.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved {len(df)} unique RDKit-validated analogs to {out}")


if __name__ == "__main__":
    main()
