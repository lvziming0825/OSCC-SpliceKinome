<div align="center">

<img src="assets/OSCC_SpliceKinome_Hero_Banner.png" alt="OSCC-SpliceKinome Visual Abstract Banner" width="100%" />

# OSCC-SpliceKinome

**Exon-Skipping Allostery Unlocks Distal Ser/Thr Kinase Docking on Orphan Phosphosites to Drive Invasion and EGFR Escape in HPV-Negative Oral Cancer**

[![Target Journal](https://img.shields.io/badge/Target%20Journal-Genome%20Medicine-003B73?style=flat-square)](https://genomemedicine.biomedcentral.com/)
[![Pure Oral Cohort](https://img.shields.io/badge/Pure%20HPV--%20OSCC-n%20%3D%20436%20Patients-0D9488?style=flat-square)](#overview)
[![Single-Cell & Visium](https://img.shields.io/badge/scRNA%20%2B%2010x%20Visium-21%2C694%20Units-0284C7?style=flat-square)](#animated-3d--spatial-demonstrations)
[![TRIPOD+AI](https://img.shields.io/badge/TRIPOD%2BAI-SHA--256%20Zero--Leakage-D97706?style=flat-square)](#reproducible-pipeline--code-architecture)
[![Python](https://img.shields.io/badge/Python-3.11%2B%20(uv%20run)-3776AB?style=flat-square)](#quick-start)

**Authors:** Yang Lyu<sup>†</sup>, Xiuping Ding<sup>†</sup>, and Fengcong Wang<sup>*</sup>  
*(<sup>†</sup>Equal first-author contribution; <sup>*</sup>Corresponding author)*

</div>

---

## Overview

**`OSCC-SpliceKinome`** is an end-to-end multi-scale translational proteogenomics, single-cell/spatial transcriptomics, and all-atom structural oncology framework dissecting invasive-front plasticity in anatomically purified **human papillomavirus-negative oral squamous cell carcinoma (HPV-negative OSCC)**:

1. **Anatomical & Viral Purity Firewall (`n = 436` Patients + `57` Pure Oral SCC Cell Lines):** Eliminates hidden laryngeal (`C32`), oropharyngeal/tonsillar/base-of-tongue (`C01.9/C09/C10`), hypopharyngeal, and `HPV+` confounding across East Asian discovery (*CGU-OSCC*, `n = 103` paired T/N proteomes & phosphoproteomes) and Western blind-validation cohorts (*CPTAC-OSCC* `n = 52`, *TCGA-OSCC* `n = 281`).
2. **Cis/Trans Cassette-Exon Gatekeepers & Host-Normalized Phospho-Stoichiometry (`ΔOccupancy`):** Integrates single-cell-conditioned megabase cis-splicing vulnerability modeling (*AlphaGenome 2*, `1 Mb` + `256` raw-integer-UMI leading-edge p-EMT cells), empirical *TCGA-OSCC* primary-tumor cassette-exon PSI (`n = 274` tumors vs `28` oral normals), and structure-informed Ser/Thr kinome reconstruction (*AlphaFold Kinome*, `372` active Ser/Thr kinases, `0% pTyr`).
3. **>15 Å Distal Kinase Docking & 37.0 °C Dynamics:** Symmetrical dual-engine all-atom co-folding (*AlphaFold 3* + *Boltz-2*, `ρ = 0.654`) and `150 ns` physiological (`37.0 °C`) catalytic-interface dynamics (*OpenMM 8*, `CHARMM36m`) demonstrate how cassette-exon skipping (*NUMBL* `ΔEx9`, *CTTN* `SV1 ΔEx11`, *PPFIA1* `ΔEx21`) relieves steric hindrance to recruit `3q26` *PRKCI*, *PAK1*, *MARK2*, *PRKACB*, and *CSNK2A1*.
4. **TRIPOD+AI Blind Validation & Subfamily-Selective Dual-Kinase Therapy:** Pre-specified discovery weights locked via SHA-256 (`05b1252c...`) replicate `5/5` detected sites in *CPTAC-OSCC*, independently predict *TCGA-OSCC* perineural invasion (`n = 213`; multivariable `OR = 2.16`, `p = 0.0128`), localize to *10x Visium* invasive leading edges (`5,802` spots; epithelial-purity-adjusted `MixedLM β = +0.73`, `1,000`-block spatial permutation `p = 0.001`), and nominate crystal-verified selective `3q26` *PRKCI* inhibition (**CRT0066854**) paired with **silmitasertib** (*CSNK2A1*) or **FRAX597** (*PAK1*) to overcome *gefitinib* escape.

---

## Animated 3D & Spatial Demonstrations

### 1. Exon-Skipping Allostery & 37.0 °C Catalytic-Interface Dynamics (Video S1)
<p align="center">
  <img src="assets/demos/Video_S1_PyMOL3D_ExonSkipping_Allostery_and_37C_MD.gif" alt="Video S1 - PyMOL 3D Exon-Skipping Allostery and 37C MD" width="88%" />
</p>

> **Mechanism:** Skipping of *NUMBL* cassette exon 9 (`Δaa 347–387`) relieves IDR steric gating, enabling `3q26` *PRKCI*-PB1 distal recruitment and `Ser324–Asp378` (`2.45 Å`) attack geometry across `37.0 °C` explicit-solvent `OpenMM 8` trajectories.

### 2. In-Situ `10x Visium` Spatial Tomography of the Oral Invasive Front (Video S2)
<p align="center">
  <img src="assets/demos/Video_S2_Spatial_Visium_InvasiveFront_Tomography.gif" alt="Video S2 - 10x Visium Spatial Tomography" width="88%" />
</p>

> **Spatial Resolution of Bulk-RNA Dilution:** Across `5,802` Visium spots in four Stage IVA HPV-negative OSCC cryosections (`GSE208253`), the disjoint 16-gene splice–kinase program concentrates sharply at the infiltrating Leading Edge (`MixedLM β = +0.73`, `p = 5.81 × 10⁻⁹³`) and its `6-NN` osteolytic/neurotropic stromal halo (`β = +1.27`, `p = 3.03 × 10⁻¹¹⁷`).

### 3. Paralog-Audited 3D ATP-Pocket Selectivity & EGFR-Escape Reversal (Video S3)
<p align="center">
  <img src="assets/demos/Video_S3_PyMOL3D_Pocket_Selectivity_and_EGFR_Escape.gif" alt="Video S3 - PyMOL 3D ATP-Pocket Selectivity and EGFR Escape Reversal" width="88%" />
</p>

> **Therapeutic Selectivity Audit:** Ray-traced ATP-pocket structures of *CSNK2A1*–**silmitasertib** (`13.4 nM`) and `3q26` *PRKCI*–**CRT0066854** (`516 nM` predicted / `132 nM` crystal-verified selective aPKC lead, exposing *sotrastaurin* conventional-PKC paralog leakage), integrated with *GAPDH*-calibrated *CellGemma* perturbation and *DepMap*/*GDSC2* pure oral SCC cell line validation.

---

## Sanitized 3D Structural & PyMOL Session Archives (`structural_archives/`)

To keep the journal portal submission compact while protecting unpublished patient-level/screening tables under peer review, all **non-confidential three-dimensional atomic coordinates and interactive PyMOL sessions** are openly archived directly in [`structural_archives/`](structural_archives/):

| Archive File | Contents (100% Pure 3D Coordinates & Sessions) | Format |
| :--- | :--- | :--- |
| [`AF3_TriState_3D_Complexes_Clean.zip`](structural_archives/AF3_TriState_3D_Complexes_Clean.zip) | Top-ranked *AlphaFold 3* tri-state holo-complexes (`20` jobs across `C1–C5`: `_model_0.cif`, confidence JSONs, & job manifests) | `.cif`, `.json` |
| [`Boltz2_CoFolding_and_Pocket_Poses_Clean.zip`](structural_archives/Boltz2_CoFolding_and_Pocket_Poses_Clean.zip) | Orthogonal *Boltz-2* protein–substrate complexes (`15` `.cif` models) + paralog-audited kinase–ligand ATP-pocket poses (`18` `.cif` models) | `.cif` |
| [`OpenMM_37C_Catalytic_Frames_and_PyMOL_Sessions_Clean.zip`](structural_archives/OpenMM_37C_Catalytic_Frames_and_PyMOL_Sessions_Clean.zip) | `37.0 °C` `0.15 M NaCl` *OpenMM 8* catalytic-interface `.pdb` structures (`6` trajectories) + `8` inspectable *PyMOL* `.pse` ray-trace sessions | `.pdb`, `.pse` |

*(Note: Quantitative clinical, phosphoproteomic, spatial mixed-effects, and drug-screening summary worksheets `Tables S1–S8` are supplied to editors and reviewers as `Additional file 1` via the Genome Medicine submission portal and will be released in full upon formal publication.)*

---

## Reproducible Pipeline & Code Architecture

```text
OSCC-SpliceKinome/
├── assets/
│   ├── OSCC_SpliceKinome_Hero_Banner.png          # Widescreen Graphical Overview
│   └── demos/                                     # Embedded 3D & Spatial Animated GIFs (S1–S3)
├── configs/
│   └── oscc_invasive_front_rewire.yaml            # Anatomical purity whitelist, modality firewall & seed config
├── scripts/                                       # Deterministic PEP-723 `uv run` Python scripts (Stages 1–4)
├── structural_archives/                           # Sanitized 3D .cif / .pdb / .pse structural bundles
└── LICENSE
```

### Quick Start

All pipeline scripts declare inline PEP-723 dependencies and execute deterministically via [`uv`](https://docs.astral.sh/uv/):

```bash
# Stage 1A: Pure HPV-negative oral cavity anatomical & viral purification audit
uv run scripts/run_stage1a_cp1_pipeline.py

# Stage 1B–4: Exon-skipping alignment, biostatistics, spatial MixedLM & DepMap/GDSC2 validation
uv run scripts/stage4/rev01_stage1b_exon_alignment_and_empirical_psi.py
uv run scripts/stage4/rev02_biostats_spatial_lmm_and_depmap_wetlab.py
```

---

## Terms, Licensing & Upstream Model Attributions

- **Pipeline Code:** Released under the MIT License (`LICENSE`).
- **Upstream Model & Database Compliance:** *AlphaGenome 2* (`alphagenome.models.v2`; https://alphagenome.google/terms) is used strictly for non-commercial molecular cis-splicing research without clinical diagnostic claims. *AlphaFold Kinome* predictions and *AlphaFold 3* Server outputs are used under `CC BY-NC 4.0` (https://alphafold.ebi.ac.uk/terms; incorporating UniProt and EPSD annotations). Primary clinical and cell-line datasets are accessed from NCI PDC, NCI GDC, UCSC Xena/Toil, NCBI GEO, Broad DepMap, and Sanger GDSC2 under their respective open academic terms.
