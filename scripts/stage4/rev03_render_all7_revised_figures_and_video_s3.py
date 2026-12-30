# /// script
# requires-python = ">=3.10, <3.13"
# dependencies = [
#   "pymol-open-source-whl",
#   "rdkit>=2024.3.5",
#   "gemmi>=0.6.5",
#   "numpy>=1.26.0",
#   "pandas>=2.2.0,<3.0",
#   "scipy>=1.13.0",
#   "matplotlib>=3.9.0",
#   "imageio>=2.35.0",
#   "imageio-ffmpeg>=0.5.1",
#   "pillow>=10.4.0",
# ]
# ///
"""
OSCC-SpliceKinome | Peer-Review Master Figure & Video S3 v2 Renderer (rev03)
Rebuilds all 7 Main Figures (Figures 1–7, strictly ZERO internal figure captions or banners —
bold lowercase panel tags a, b, c, d, e only!) and aligns Video S3 v2 with Selective PRKCI Lead CRT0066854
(while keeping all v1 videos 100% untouched).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import time
from pathlib import Path

os.environ["PYOPENGL_PLATFORM"] = "osmesa"
import pymol
pymol.pymol_argv = ["pymol", "-cq"]
pymol.finish_launching()
from pymol import cmd, util

import gemmi
import imageio.v2 as iio
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D
from scipy import stats
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
AFDB_DIR = ROOT / "data" / "raw" / "stage3_structures" / "afdb"
S1B_DIR = ROOT / "results" / "stage1b_ag2_splicing"
S2_DIR = ROOT / "results" / "stage2_orphan_kinome"
S3_DIR = ROOT / "results" / "stage3_af3_distal_md"
S4_DIR = ROOT / "results" / "stage4_blind_validation"
REV_DIR = ROOT / "results" / "peer_review_revisions"
FIG_DIR = ROOT / "figures"
VID_DIR = ROOT / "supplementary_videos"
PSE_DIR = VID_DIR / "pymol_sessions"
WORK_DIR = VID_DIR / "v2_work"
ART_DIR = Path(r"C:\Users\Windows\.gemini\antigravity\brain\ad70bbec-92ac-4bf6-b8cd-f424b236f1e3")

FIG_DIR.mkdir(parents=True, exist_ok=True)
PSE_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR.mkdir(parents=True, exist_ok=True)


def set_pub_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
        "font.size": 8.8,
        "axes.labelsize": 9.3,
        "axes.titlesize": 14.0,
        "axes.titleweight": "bold",
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "axes.edgecolor": "#222222",
        "axes.linewidth": 0.85,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_fig_and_sync(fig: plt.Figure, filename_png: str) -> Path:
    out_png = FIG_DIR / filename_png
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white", transparent=False)
    fig.savefig(out_png.with_suffix(".pdf"), bbox_inches="tight", facecolor="white", transparent=False)
    plt.close(fig)
    shutil.copy2(out_png, ART_DIR / out_png.name)
    print(f"[RENDERED FIGURE] {out_png.name}")
    return out_png


def apply_pymol_studio() -> None:
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("ray_trace_mode", 0)
    cmd.set("ray_shadows", 1)
    cmd.set("ray_shadow_decay_factor", 0.12)
    cmd.set("ambient", 0.46)
    cmd.set("direct", 0.52)
    cmd.set("reflect", 0.40)
    cmd.set("specular", 0.44)
    cmd.set("shininess", 45.0)
    cmd.set("two_sided_lighting", 1)
    cmd.set("antialias", 1)
    cmd.set("transparency_mode", 2)
    cmd.set("depth_cue", 1)
    cmd.set("ray_trace_fog", 0.10)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_flat_sheets", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_loop_radius", 0.22)
    cmd.set("surface_quality", 0)


def render_rdkit_badge(smiles: str, width: int = 230, height: int = 128) -> Image.Image:
    mol = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DCairo(width * 2, height * 2)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 2.4
    opts.padding = 0.06
    opts.clearBackground = True
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    im = Image.open(io.BytesIO(drawer.GetDrawingText())).convert("RGB")
    return im.resize((width, height), Image.Resampling.LANCZOS)


# ==============================================================================
# FIGURE 1: Standardized scRNA Shifts, Stage-3-Aligned AG2 Cis-Splicing, & Empirical TCGA Exon PSI
# ==============================================================================
def render_figure1() -> Path:
    set_pub_style()
    sf_df = pd.read_csv(REV_DIR / "01_standardized_singlecell_splicing_shifts.csv").set_index("gene_symbol")
    ag2_df = pd.read_csv(REV_DIR / "01_stage1b_stage3_aligned_ag2_splicing.csv")
    psi_df = pd.read_csv(REV_DIR / "01_tcga_oscc_empirical_exon_usage_psi.csv")

    fig = plt.figure(figsize=(18.6, 9.5), dpi=300)
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.08, 1.15], height_ratios=[1.04, 1.0], wspace=0.38, hspace=0.36)

    # Panel a: Standardized Z-shift across GSE215403 (10x Raw-UMI) and GSE103322 (Smart-seq2) — ZERO arbitrary 0.45x scaling!
    ax_a = fig.add_subplot(gs[0, 0])
    genes_order = [
        "LAMC2", "TGFBI", "PDPN", "CALD1", "CTTN",
        "RBFOX2", "SRSF1", "YBX1", "PPFIA1", "NUMBL", "RUNX2", "KCNAB2",
        "ESRP1", "ESRP2",
    ][::-1]
    ya = np.arange(len(genes_order))
    z10 = [np.clip(float(sf_df.loc[g, "gse215403_standardized_z"]), -2.5, 9.0) for g in genes_order]
    zpu = [np.clip(float(sf_df.loc[g, "gse103322_standardized_z"]), -2.5, 9.0) for g in genes_order]
    ax_a.barh(ya + 0.17, z10, height=0.32, color="#D55E00", alpha=0.88, label="GSE215403 10x Raw-UMI (p-EMT vs Whole Basal Pool)")
    ax_a.barh(ya - 0.17, zpu, height=0.32, color="#0072B2", alpha=0.86, label="GSE103322 Smart-seq2 (Intra-Malignant p-EMT High vs Low)")
    ax_a.axvline(0, color="#222222", lw=0.9, ls="--")
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(genes_order, fontweight="bold")
    ax_a.set_xlim(-1.4, 9.8)
    ax_a.set_xlabel("Standardized Transcriptomic Shift (Z-score; display capped at +9.0)")
    ax_a.set_title("a", loc="left", pad=6)
    ax_a.legend(frameon=False, fontsize=7.6, loc="lower right")
    ax_a.grid(True, axis="x", linestyle=":", alpha=0.45)

    # Panel b: Stage-3-Aligned Cassette Exon Cis-Vulnerability (AlphaGenome Atlas AVI Phred & 18-Modality De-confounding)
    ax_b = fig.add_subplot(gs[0, 1])
    ag2_s = ag2_df.sort_values("avi_phred", ascending=True).reset_index(drop=True)
    yb = np.arange(len(ag2_s))
    lbl_b = [
        f"{r['gene_symbol']} Ex{int(r['target_exon_number_5to3'])}\n({r['stage3_construct_exon_label'].split('(')[1].rstrip(')')})"
        for _, r in ag2_s.iterrows()
    ]
    ax_b.barh(
        yb, ag2_s["avi_phred"].values, height=0.52,
        color=["#CC79A7" if ap else "#009E73" for ap in ag2_s["is_apobec_ct_cg_spectrum"]],
        edgecolor="#222222", lw=0.65,
    )
    ax_b.axvline(20.0, color="#B22222", lw=1.0, ls=":", label="Top 1% Genome SNV (Phred 20)")
    ax_b.axvline(30.0, color="#4B0082", lw=1.0, ls="--", label="Top 0.1% Genome SNV (Phred 30)")
    for i, (_, r) in enumerate(ag2_s.iterrows()):
        v_short = str(r["lead_variant_1b"]).split(":", 1)[1]
        ax_b.text(
            float(r["avi_phred"]) + 0.7, i,
            f"Phred {r['avi_phred']:.1f} [APOBEC {v_short}]\nSplice FI = {r['fi_merged_splicing']:.2f} | AlphaMissense FI = {r['fi_alphamissense_confounder']:.2f}",
            va="center", fontsize=7.5, fontweight="bold", color="#1E293B",
        )
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels(lbl_b, fontweight="bold", fontsize=8.3)
    ax_b.set_xlim(0, 68.0)
    ax_b.set_ylim(-0.85, len(ag2_s) - 0.30)
    ax_b.set_xlabel("AlphaGenome Atlas AVI Phred Score (Stage-3 Cassette Exon Boundaries)")
    ax_b.set_title("b", loc="left", pad=6)
    ax_b.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.5, loc="lower right")
    ax_b.grid(True, axis="x", linestyle=":", alpha=0.45)

    # Panel c: AlphaGenome 2 (1 Mb + 256 Integer-UMI p-EMT Cells) Signed ALT - REF Splice-Junction Delta
    ax_c = fig.add_subplot(gs[1, 0])
    yc = np.arange(len(ag2_s))
    loss_v = ag2_s["ag2_signed_canonical_junction_loss_delta"].values
    gain_v = ag2_s["ag2_signed_skipping_or_cryptic_gain_delta"].values
    ax_c.barh(yc - 0.17, loss_v, height=0.31, color="#3B528B", edgecolor="#222222", lw=0.55, label="Canonical Exon-Inclusion Junction Loss (ALT − REF < 0)")
    ax_c.barh(yc + 0.17, gain_v, height=0.31, color="#E69F00", edgecolor="#222222", lw=0.55, label="Exon-Skipping / Cryptic Junction Gain (ALT − REF > 0)")
    ax_c.axvline(0, color="#222222", lw=0.9)
    for i, (_, r) in enumerate(ag2_s.iterrows()):
        lv = float(r["ag2_signed_canonical_junction_loss_delta"])
        gv = float(r["ag2_signed_skipping_or_cryptic_gain_delta"])
        arc_tag = " (Full ΔEx11 Skip Arc)" if bool(r["is_full_exon_skipping_junction_arc"]) else ""
        ax_c.text(gv + 0.7, i + 0.17, f"+{gv:.2f}{arc_tag}", va="center", ha="left", fontsize=7.4, fontweight="bold", color="#8C510A")
        ax_c.text(lv - 0.7, i - 0.17, f"{lv:.2f}", va="center", ha="right", fontsize=7.4, fontweight="bold", color="#253494")
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([f"{r['gene_symbol']} Ex{int(r['target_exon_number_5to3'])}\n(→{r['master_kinase_wired']})" for _, r in ag2_s.iterrows()], fontweight="bold", fontsize=8.3)
    ax_c.set_xlim(-47.5, 45.0)
    ax_c.set_xlabel("AlphaGenome 2 (1 Mb) Signed Splice-Junction Usage Δ (ALT − REF)")
    ax_c.set_title("c", loc="left", pad=6)
    ax_c.legend(frameon=False, fontsize=7.5, loc="lower left")
    ax_c.grid(True, axis="x", linestyle=":", alpha=0.45)

    # Panel d: Empirical Primary Tumor Exon/Promoter Usage & Non-Canonical Isoform Fraction in Pure HPV- TCGA-OSCC (n=274 T vs 28 N)
    ax_d = fig.add_subplot(gs[1, 1])
    psi_order = ["RUNX2", "KCNAB2", "CTTN", "PPFIA1", "CALD1", "NUMBL"][::-1]
    psi_s = psi_df.set_index("gene_symbol").loc[psi_order].reset_index()
    yd = np.arange(len(psi_s))
    d_vals = psi_s["delta_rel_log2_inclusion_T_minus_N"].values
    cols_d = ["#0072B2" if v < 0 else "#D55E00" for v in d_vals]
    ax_d.barh(yd, d_vals, height=0.52, color=cols_d, alpha=0.88, edgecolor="#222222", lw=0.65)
    ax_d.axvline(0, color="#222222", lw=0.9, ls="--")
    label_map_d = {
        "RUNX2": "RUNX2 P1→P2\n(Promoter Switch)",
        "KCNAB2": "KCNAB2 Ex2\n(42 bp, Δ26–39)",
        "CTTN": "CTTN Ex11\n(111 bp, SV1)",
        "PPFIA1": "PPFIA1 Ex21\n(201 bp, Δ889–955)",
        "CALD1": "CALD1 Ex9\n(141 bp, l-CALD1)",
        "NUMBL": "NUMBL Ex9\n(123 bp, Δ347–387)",
    }
    for i, (_, r) in enumerate(psi_s.iterrows()):
        dv = float(r["delta_rel_log2_inclusion_T_minus_N"])
        pv = float(r["mannwhitney_two_sided_p_T_vs_N"])
        nm_f = r["toil_non_canonical_isoform_fraction_tumor"]
        iso_txt = f" | Non-MANE Iso = {100*float(nm_f):.0f}%" if pd.notna(nm_f) and float(nm_f) >= 0 else ""
        p_txt = f"p = {pv:.2e}" if pv < 1e-3 else f"p = {pv:.3f}"
        if dv < 0:
            ax_d.text(dv - 0.012, i, f"{dv:+.3f} ({p_txt}{iso_txt})", va="center", ha="right", fontsize=7.3, fontweight="bold", color="#0F172A")
        else:
            ax_d.text(dv + 0.012, i, f"{dv:+.3f} ({p_txt}{iso_txt})", va="center", ha="left", fontsize=7.3, fontweight="bold", color="#0F172A")
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([label_map_d[g] for g in psi_s["gene_symbol"]], fontweight="bold", fontsize=8.2)
    ax_d.set_xlim(-0.96, 0.98)
    ax_d.set_xlabel("Empirical TCGA-OSCC Exon Inclusion Shift Δlog2(Exon/Constitutive) (n = 274 T vs 28 N)")
    ax_d.set_title("d", loc="left", pad=6)
    ax_d.grid(True, axis="x", linestyle=":", alpha=0.45)

    return save_fig_and_sync(fig, "Figure1_AG2_CisSplicing_and_SingleCell_pEMT.png")


# ==============================================================================
# FIGURE 2: Stoichiometry ΔOccupancy Landscape, Multi-Axis Coupling, & True ΔOccupancy KM + Risk Table
# ==============================================================================
def kaplan_meier_exact(times_yr: np.ndarray, events: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(times_yr)
    t = times_yr[order]
    e = events[order]
    uniq_t = np.unique(t[e == 1])
    xs = [0.0]
    ys = [1.0]
    surv = 1.0
    for ut in uniq_t:
        n_risk = float(np.sum(t >= ut))
        d = float(np.sum((t == ut) & (e == 1)))
        if n_risk > 0:
            xs.append(float(ut))
            ys.append(surv)
            surv *= (1.0 - d / n_risk)
            xs.append(float(ut))
            ys.append(surv)
    if len(t) > 0 and t[-1] > xs[-1]:
        xs.append(float(t[-1]))
        ys.append(surv)
    # Censoring coordinates
    cens_t = t[e == 0]
    cens_y = []
    xs_arr, ys_arr = np.array(xs), np.array(ys)
    for ct in cens_t:
        idx = np.searchsorted(xs_arr, ct, side="right") - 1
        cens_y.append(float(ys_arr[max(0, idx)]))
    return xs_arr, ys_arr, cens_t, np.array(cens_y)


def render_figure2() -> Path:
    set_pub_style()
    full_screen = pd.read_csv(S2_DIR / "01_cgu_unbiased_26k_pser_pthr_screen_full.csv")
    cand_df = pd.read_csv(S2_DIR / "01_cgu_prioritized_invasive_orphan_pser_pthr_candidates.csv")
    pat_surv = pd.read_csv(REV_DIR / "02_cgu_patient_delta_occupancy_survival_vectors.csv")
    surv_ci = pd.read_csv(REV_DIR / "02_cgu_149switches_delta_occupancy_vs_raw_cox_ci.csv").set_index("site_label")

    fig = plt.figure(figsize=(19.6, 5.75), dpi=300)
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.18, 1.12, 1.12], height_ratios=[4.2, 1.05], wspace=0.44, hspace=0.26)

    # Panel a: ΔOccupancy Scatter (spanning both rows)
    ax_a = fig.add_subplot(gs[:, 0])
    sub = full_screen.dropna(subset=["mean_log2fc_occupancy_controlled", "fdr_occupancy", "rho_invasive_front_composite"]).copy()
    x = sub["mean_log2fc_occupancy_controlled"].values
    y = -np.log10(sub["fdr_occupancy"].clip(lower=1e-16).values)
    sig = (sub["mean_log2fc_occupancy_controlled"] > 0.25) & (sub["fdr_occupancy"] < 0.05) & (sub["rho_invasive_front_composite"] > 0.25)

    ax_a.scatter(x[~sig], y[~sig], s=8, c="#CCCCCC", alpha=0.45, rasterized=True, label="Background pSer/pThr (0% pTyr)")
    sc = ax_a.scatter(
        x[sig], y[sig], s=23, c=sub.loc[sig, "rho_invasive_front_composite"].values,
        cmap="magma_r", vmin=0.22, vmax=0.60, alpha=0.88, label="Hyper-Occupied Invasive Switches (n = 654)",
    )
    cbar = plt.colorbar(sc, ax=ax_a, fraction=0.042, pad=0.02)
    cbar.set_label("Invasive-Front Composite Spearman ρ", fontsize=8.2)

    callouts = {
        "CALD1:S643": (2.22, 16.0),
        "KCNAB2:S112": (2.30, 14.5),
        "EPB41:S709": (2.35, 13.0),
        "NUMBL:S324": (2.22, 11.4),
        "CTTN:S150": (2.25, 9.8),
        "RUNX2:S28": (2.20, 8.2),
        "PPFIA1:S763": (2.08, 6.6),
        "YBX1:S174": (2.05, 5.0),
    }
    u_cand = cand_df.drop_duplicates("site_label").set_index("site_label")
    for sl_key, (tx, ty) in callouts.items():
        if sl_key not in u_cand.index:
            continue
        r = u_cand.loc[sl_key]
        ox = float(r["mean_log2fc_occupancy_controlled"])
        oy = float(-np.log10(max(1e-16, float(r["fdr_occupancy"]))))
        lbl_tag = "CTTN:S150†" if sl_key == "CTTN:S150" else sl_key
        ax_a.annotate(
            lbl_tag, xy=(ox, oy), xytext=(tx, ty), fontsize=7.8, fontweight="bold",
            arrowprops={"arrowstyle": "->", "lw": 0.75, "color": "#222222"},
        )
    ax_a.set_xlim(-1.6, 3.85)
    ax_a.set_ylim(-0.3, 19.3)
    ax_a.axvline(0.25, color="#444444", lw=0.85, ls="--")
    ax_a.axhline(-np.log10(0.05), color="#444444", lw=0.85, ls="--")
    ax_a.set_xlabel("Stoichiometry Shift: ΔOccupancy = ΔPhospho(T−N) − ΔProtein(T−N) (log2FC)")
    ax_a.set_ylabel("−log10(BH FDR Occupancy; capped at 1e−16)")
    ax_a.set_title("a", loc="left", pad=6)
    ax_a.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.6, loc="upper left")

    # Panel b: Multi-Axis Coupling Heatmap (spanning both rows)
    ax_b = fig.add_subplot(gs[:, 1])
    flagship_labels = [
        "CALD1:S643", "CTTN:S150", "CTTN:T401", "PPFIA1:S763",
        "EPB41:S709", "RUNX2:S28", "NUMBL:S324", "KCNAB2:S112",
        "YBX1:S174", "HDGF:S165", "PHRF1:S915", "MAP1B:S1779",
    ]
    present_labels = [lb for lb in flagship_labels if lb in u_cand.index]
    mat_cols = ["rho_pemt_axis", "rho_osteolysis_id1_axis", "rho_pni_id2_axis", "rho_splicing_switch_axis"]
    mat = u_cand.loc[present_labels, mat_cols].values.astype(float)
    im = ax_b.imshow(mat, cmap="RdBu_r", vmin=-0.45, vmax=0.68, aspect="auto")
    ax_b.set_xticks(np.arange(4))
    ax_b.set_xticklabels(["p-EMT\nFront", "Osteolysis\n(ID-1 Bone)", "PNI\n(ID-2 Nerve)", "Splicing\nSwitch"], fontsize=8.2, fontweight="bold")
    ax_b.set_yticks(np.arange(len(present_labels)))
    ax_b.set_yticklabels(["CTTN:S150†" if lb == "CTTN:S150" else lb for lb in present_labels], fontsize=8.3, fontweight="bold")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            ax_b.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=7.5, fontweight="bold", color="white" if abs(val) > 0.36 else "#111111")
    plt.colorbar(im, ax=ax_b, fraction=0.045, pad=0.02, label="Spearman ρ (n = 103 Pure OSCC)")
    ax_b.set_title("b", loc="left", pad=6)

    # Panel c: TRUE Host-Protein-Subtracted ΔOccupancy Kaplan-Meier + Censoring Ticks + Number-at-Risk Sub-Table!
    ax_c = fig.add_subplot(gs[0, 2])
    ax_risk = fig.add_subplot(gs[1, 2])

    sub_km = pat_surv.dropna(subset=["NUMBL_S324_delta_occupancy", "os_years", "os_event"]).copy()
    med_occ = float(sub_km["NUMBL_S324_delta_occupancy"].median())
    hi_m = (sub_km["NUMBL_S324_delta_occupancy"] >= med_occ).values
    lo_m = ~hi_m

    t_yr = np.minimum(sub_km["os_years"].values, 6.0)
    ev = sub_km["os_event"].values.astype(int)
    # Censor events beyond 6.0 yr display window for clean risk-table alignment
    ev_disp = np.where(sub_km["os_years"].values > 6.0, 0, ev)

    xl, yl, cl_t, cl_y = kaplan_meier_exact(t_yr[lo_m], ev_disp[lo_m])
    xh, yh, ch_t, ch_y = kaplan_meier_exact(t_yr[hi_m], ev_disp[hi_m])

    ax_c.plot(xl, yl, lw=2.2, color="#0072B2", label=f"NUMBL:pS324 ΔOcc Low (n = {int(np.sum(lo_m))})")
    ax_c.plot(xh, yh, lw=2.2, color="#D55E00", label=f"NUMBL:pS324 ΔOcc High (n = {int(np.sum(hi_m))})")
    ax_c.scatter(cl_t, cl_y, marker="+", s=46, color="#0072B2", linewidths=1.2, zorder=4)
    ax_c.scatter(ch_t, ch_y, marker="+", s=46, color="#D55E00", linewidths=1.2, zorder=4)

    r_nb = surv_ci.loc["NUMBL:S324"]
    ax_c.text(
        0.04, 0.08,
        f"Host-Subtracted ΔOccupancy (n = {len(sub_km)})\n"
        f"Cox HR = {r_nb['delta_occupancy_cox_hr_high_vs_low']:.2f} "
        f"(95% CI {r_nb['delta_occupancy_hr_95ci_low']:.2f}–{r_nb['delta_occupancy_hr_95ci_high']:.2f}, p = {r_nb['delta_occupancy_cox_p']:.4f})\n"
        f"Multivar. HR = {r_nb['multivar_delta_occupancy_hr']:.2f} "
        f"(95% CI {r_nb['multivar_hr_95ci_low']:.2f}–{r_nb['multivar_hr_95ci_high']:.2f}, p = {r_nb['multivar_cox_p']:.4f})",
        transform=ax_c.transAxes, fontsize=7.4, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.33", "facecolor": "#FFF8F0", "edgecolor": "#D55E00", "lw": 0.8},
    )
    ax_c.set_xlim(0.0, 6.0)
    ax_c.set_ylim(0.0, 1.05)
    ax_c.set_ylabel("Overall Survival Probability")
    ax_c.set_title("c", loc="left", pad=6)
    ax_c.legend(frameon=False, fontsize=7.8, loc="upper right")
    ax_c.grid(True, linestyle=":", alpha=0.45)

    # Number at risk sub-table (0, 1, 2, 3, 4, 5, 6 years)
    risk_ticks = [0, 1, 2, 3, 4, 5, 6]
    ax_risk.set_xlim(0.0, 6.0)
    ax_risk.set_ylim(-0.6, 1.6)
    ax_risk.spines["left"].set_visible(False)
    ax_risk.spines["bottom"].set_visible(True)
    ax_risk.set_yticks([1.0, 0.1])
    ax_risk.set_yticklabels(["ΔOcc Low", "ΔOcc High"], fontsize=7.8, fontweight="bold")
    for ytick, col_r in zip(ax_risk.get_yticklabels(), ["#0072B2", "#D55E00"]):
        ytick.set_color(col_r)
    for xt in risk_ticks:
        n_lo = int(np.sum(sub_km.loc[lo_m, "os_years"].values >= xt))
        n_hi = int(np.sum(sub_km.loc[hi_m, "os_years"].values >= xt))
        ax_risk.text(xt, 1.0, str(n_lo), ha="center", va="center", fontsize=7.8, fontweight="bold", color="#0072B2")
        ax_risk.text(xt, 0.1, str(n_hi), ha="center", va="center", fontsize=7.8, fontweight="bold", color="#D55E00")
    ax_risk.set_xticks(risk_ticks)
    ax_risk.set_xlabel("Follow-Up Time (Years) — Number at Risk", fontsize=8.5, fontweight="bold")

    return save_fig_and_sync(fig, "Figure2_CGU_Stoichiometry_Orphan_Phospho_Landscape.png")


# ==============================================================================
# FIGURE 3: Transparent Global + Amplicon-Anchored Kinome Ranking & High-Contrast Bubble Matrix
# ==============================================================================
def render_figure3() -> Path:
    set_pub_style()
    hub_df = pd.read_csv(S2_DIR / "02_master_hub_ser_thr_kinases_ranking.csv")
    hub_df["global_rank"] = np.arange(1, len(hub_df) + 1)
    edges_df = pd.read_csv(S2_DIR / "02_gated_372_ser_thr_kinome_orphan_wiring_edges.csv")

    fig, axes = plt.subplots(1, 2, figsize=(17.4, 5.8), dpi=300, gridspec_kw={"width_ratios": [1.08, 1.32]})
    fig.subplots_adjust(wspace=0.34)

    # Panel a: Top 10 Global Hubs + OSCC Amplicon-Anchored Precision Bottlenecks (#12 CSNK2A1, #25 PRKCI [3q26], #47 MARK2 [11q13])
    ax_a = axes[0]
    show_genes = ["CDK1", "PRKACB", "PRKACA", "AKT1", "DYRK2", "PAK1", "PAK2", "HIPK2", "PRKCA", "CSNK2A1", "PRKCI", "MARK2"]
    sub_h = hub_df[hub_df["kinase_gene"].isin(show_genes)].sort_values("global_rank", ascending=False).reset_index(drop=True)
    ya = np.arange(len(sub_h))
    druggable_five = {"PRKACB", "PAK1", "CSNK2A1", "PRKCI", "MARK2"}
    bar_cols = ["#D55E00" if g in druggable_five else "#4C72B0" for g in sub_h["kinase_gene"]]
    ax_a.barh(ya, sub_h["master_hub_convergence_score"].values, height=0.60, color=bar_cols, alpha=0.90, edgecolor="#222222", lw=0.65)

    role_tags = {
        "PRKCI": " [3q26.2 Amplicon]",
        "MARK2": " [11q13 PPFIA1 #1]",
        "PAK1": " [11q13 CTTN #1†]",
        "CSNK2A1": " [YBX1 Loop #1]",
        "PRKACB": " [PNI/Bone Hub]",
    }
    for i, (_, r) in enumerate(sub_h.iterrows()):
        g = str(r["kinase_gene"])
        extra = role_tags.get(g, "")
        ax_a.text(
            float(r["master_hub_convergence_score"]) + 0.35, i,
            f"Wired={int(r['wired_orphan_sites_total'])} (#1×{int(r['rank1_lead_orphan_sites'])}) | pEMT={r['sc10x_pct_leading_edge_pemt']:.0f}%{extra}",
            va="center", fontsize=7.4, fontweight="bold" if g in druggable_five else "normal",
            color="#992200" if g in druggable_five else "#1E293B",
        )
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([f"#{int(r['global_rank'])} {r['kinase_gene']} ({r['kinase_family']})" for _, r in sub_h.iterrows()], fontweight="bold", fontsize=8.3)
    ax_a.set_xlim(0, 38.5)
    ax_a.set_xlabel("372-Kinome Convergence Score (Orange = 5 Prioritized Bottleneck Targets)")
    ax_a.set_title("a", loc="left", pad=6)
    ax_a.grid(True, axis="x", linestyle=":", alpha=0.45)

    # Panel b: Bubble Matrix with Adaptive High-Contrast Text (#1 dark black on pale yellow/orange < 0.44, white on dark red >= 0.44)
    ax_b = axes[1]
    focus_kinases = ["PRKCI", "PRKCZ", "PAK1", "PAK2", "MARK2", "DYRK2", "PRKCA", "PRKACB", "CSNK2A1", "CDK1"]
    focus_sites = [
        "NUMBL:S324", "CTTN:S150", "CTTN:T401", "EPB41:S709",
        "PPFIA1:S763", "KIF26B:S1006", "CALD1:S643", "ITGB6:S765",
        "KCNAB2:S112", "RUNX2:S28", "YBX1:S174", "HDGF:S165", "MICAL1:S810",
    ]
    sub_e = edges_df[edges_df["kinase_gene"].isin(focus_kinases) & edges_df["site_label"].isin(focus_sites)].copy()
    k_idx = {k: i for i, k in enumerate(focus_kinases)}
    s_idx = {s: i for i, s in enumerate(focus_sites[::-1])}

    xs, ys, sizes, probs, ranks = [], [], [], [], []
    for _, r in sub_e.iterrows():
        xs.append(k_idx[r["kinase_gene"]])
        ys.append(s_idx[r["site_label"]])
        p = float(r["afk_prob_p_ks"])
        probs.append(p)
        sizes.append(p * 540.0)
        ranks.append(int(r["afk_rank_1idx"]))

    ax_b.grid(True, linestyle=":", linewidth=0.6, color="#DDDDDD", zorder=0)
    sc = ax_b.scatter(xs, ys, s=sizes, c=probs, cmap="YlOrRd", vmin=0.25, vmax=0.60, edgecolors="#222222", linewidths=0.9, zorder=3)
    for x0, y0, rk, pr in zip(xs, ys, ranks, probs):
        if rk <= 2:
            txt_col = "white" if pr >= 0.46 else "#111111"
            ax_b.text(x0, y0, f"#{rk}", ha="center", va="center", fontsize=7.3, fontweight="bold", color=txt_col, zorder=4)

    ax_b.set_xticks(np.arange(len(focus_kinases)))
    ax_b.set_xticklabels(focus_kinases, rotation=28, ha="right", fontweight="bold", fontsize=8.6)
    ax_b.set_yticks(np.arange(len(focus_sites)))
    ax_b.set_yticklabels(["CTTN:S150†" if s == "CTTN:S150" else s for s in focus_sites[::-1]], fontweight="bold", fontsize=8.3)
    ax_b.set_xlim(-0.7, len(focus_kinases) - 0.3)
    ax_b.set_ylim(-0.7, len(focus_sites) - 0.3)
    cbar = plt.colorbar(sc, ax=ax_b, fraction=0.04, pad=0.02)
    cbar.set_label("AlphaFold Kinome Calibrated P(k, s)", fontsize=8.5)
    ax_b.set_title("b", loc="left", pad=6)

    return save_fig_and_sync(fig, "Figure3_AFKinome_372_MasterHub_Wiring_Architecture.png")


# ==============================================================================
# FIGURE 4: Complete 9-Protein / 5-Complex 1-Indexed Domain Blueprint (incl. RUNX2 & MARK2 UBA/KA1)
# ==============================================================================
def extract_ca_coords_and_plddt(cif_path: Path) -> tuple[dict[int, np.ndarray], dict[int, float]]:
    st = gemmi.read_structure(str(cif_path))
    ch = st[0][0]
    coords, plddts = {}, {}
    for res in ch:
        rnum = int(res.seqid.num)
        for at in res:
            if at.name == "CA":
                coords[rnum] = np.array([at.pos.x, at.pos.y, at.pos.z], dtype=float)
                plddts[rnum] = float(at.b_iso)
                break
    return coords, plddts


def render_figure4() -> Path:
    set_pub_style()
    geom_df = pd.read_csv(S3_DIR / "04_stage3_empirical_3d_distal_geometry_baseline.csv")

    fig = plt.figure(figsize=(19.0, 10.2), dpi=300)
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.28, 1.05], height_ratios=[1.12, 0.98], wspace=0.34, hspace=0.38)

    # Panel a: Complete 9-Protein / 5-Complex Blueprint (including RUNX2 521 aa & MARK2 UBA/KA1 labels!)
    ax_a = fig.add_subplot(gs[0, 0])
    tracks = [
        ("PRKCI (596 aa, 3q26)", 596, [(25, 108, "PB1", "#0072B2"), (140, 190, "C1", "#56B4E9"), (254, 522, "Kinase (D378)", "#D55E00")], [], []),
        ("NUMBL (609 aa)", 609, [(74, 223, "PID/PTB Dock", "#009E73")], [(347, 387, "ΔEx9")], [(324, "pS324*")]),
        ("PAK1 (545 aa)", 545, [(75, 140, "CRIB", "#0072B2"), (270, 521, "Kinase (D389)", "#D55E00")], [], []),
        ("CTTN (550 aa, 11q13)", 550, [(80, 324, "F-Actin Repeats 1–7", "#88CCEE"), (348, 401, "Helical", "#009E73"), (492, 550, "SH3", "#0072B2")], [(264, 300, "ΔEx11 (SV1)")], [(150, "pS150†"), (401, "pT401*")]),
        ("MARK2 (788 aa)", 788, [(53, 304, "Kinase (D175)", "#D55E00"), (323, 362, "UBA", "#0072B2"), (739, 788, "KA1", "#009E73")], [], []),
        ("PPFIA1 (1202 aa, 11q13)", 1202, [(249, 521, "Coiled-Coil", "#88CCEE"), (878, 1120, "SAM 1–3 Dock", "#009E73")], [(889, 955, "ΔEx21")], [(763, "pS763*")]),
        ("PRKACB (351 aa)", 351, [(44, 298, "Kinase (D167)", "#D55E00"), (299, 351, "C-Tail", "#0072B2")], [], []),
        ("KCNAB2 (367 aa, PNI)", 367, [(32, 361, "Kvβ2 TIM-Barrel", "#009E73")], [(26, 39, "ΔEx2 (26–39)")], [(112, "pS112*")]),
        ("RUNX2 (521 aa, Bone)", 521, [(101, 229, "Runt (6VGD)", "#009E73")], [(1, 19, "P2 MRIPV")], [(28, "pS28*")]),
    ][::-1]

    for idx, (label, length, doms, splices, sites) in enumerate(tracks):
        ax_a.plot([0, length], [idx, idx], lw=2.8, color="#BBBBBB", zorder=1)
        for s0, e0, dname, col in doms:
            rect = mpatches.Rectangle((s0, idx - 0.22), e0 - s0, 0.44, facecolor=col, edgecolor="#222222", lw=0.7, alpha=0.92, zorder=2)
            ax_a.add_patch(rect)
            if (e0 - s0) >= 50:
                ax_a.text((s0 + e0) / 2, idx, dname, ha="center", va="center", fontsize=6.7, fontweight="bold", color="white" if col in ("#D55E00", "#0072B2", "#009E73") else "#111111", zorder=4)
            else:
                # Label compact domains like UBA (39 aa), KA1 (49 aa), and C1 (50 aa) cleanly above the domain box!
                ax_a.text((s0 + e0) / 2, idx + 0.26, dname, ha="center", va="bottom", fontsize=6.5, fontweight="bold", color=col, zorder=4)
        for ss, se, slb in splices:
            srect = mpatches.Rectangle((ss, idx - 0.28), max(14, se - ss), 0.56, facecolor="none", edgecolor="#CC79A7", lw=1.45, ls="--", zorder=3)
            ax_a.add_patch(srect)
            ax_a.text((ss + se) / 2 + (22 if se < 30 else 0), idx - 0.31, slb, ha="center", va="top", fontsize=6.5, color="#990066", fontweight="bold")
        for spos, slb in sites:
            ax_a.scatter([spos], [idx + 0.25], marker="v", s=48, color="#E60000", edgecolors="#111111", linewidths=0.6, zorder=5)
            ax_a.text(spos + (18 if spos < 40 else 0), idx + 0.32, slb, ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#B20000")

    ax_a.set_yticks(np.arange(len(tracks)))
    ax_a.set_yticklabels([t[0] for t in tracks], fontweight="bold", fontsize=8.2)
    ax_a.set_xlim(-35, 1265)
    ax_a.set_ylim(-0.85, len(tracks) - 0.15)
    ax_a.set_xlabel("UniProtKB Canonical 1-Indexed Residue Coordinate (aa)")
    ax_a.set_title("a", loc="left", pad=6)

    # Panel b: >15 A 3D Euclidean Separation across all 5 complexes
    ax_b = fig.add_subplot(gs[0, 1])
    g_rev = geom_df.iloc[::-1].reset_index(drop=True)
    yb = np.arange(len(g_rev))
    ax_b.barh(yb + 0.17, g_rev["kinase_cleft_to_distal_groove_3d_A"].values, height=0.32, color="#0072B2", alpha=0.90, label="Kinase HRD Catalytic Asp → Auxiliary Distal Dock (Å)")
    ax_b.barh(yb - 0.17, g_rev["orphan_site_to_rigid_dock_3d_A"].values, height=0.32, color="#009E73", alpha=0.90, label="Target Ser/Thr → Substrate Rigid Recruitment Domain (Å)")
    ax_b.axvline(15.0, color="#D55E00", lw=1.4, ls="--", label="15.0 Å Linear Short-Peptide PSSM Horizon")
    for i, (_, r) in enumerate(g_rev.iterrows()):
        mval = max(float(r["kinase_cleft_to_distal_groove_3d_A"]), float(r["orphan_site_to_rigid_dock_3d_A"]))
        ax_b.text(mval + 1.1, i, f"{r['kinase_cleft_to_distal_groove_3d_A']:.1f} / {r['orphan_site_to_rigid_dock_3d_A']:.1f} Å\n(ETD@10 = {r['afk_site_etd10']:.2f})", va="center", fontsize=7.5)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([f"{r['kinase_gene']} + {r['substrate_gene']}\n({r['orphan_site']})" for _, r in g_rev.iterrows()], fontweight="bold", fontsize=8.3)
    ax_b.set_xlim(0, 142.0)
    ax_b.set_xlabel("3D Euclidean Separation in AlphaFold DB v6 / PDB Monomers (Å)")
    ax_b.set_title("b", loc="left", pad=6)
    ax_b.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.3, loc="upper right")

    # Panel c: Per-Residue pLDDT Disorder-Order Profile
    ax_c = fig.add_subplot(gs[1, 0])
    _, plddt_numbl = extract_ca_coords_and_plddt(AFDB_DIR / "Q9Y6R0" / "AF-Q9Y6R0-F1-model_v6.cif")
    _, plddt_cttn = extract_ca_coords_and_plddt(AFDB_DIR / "Q14247" / "AF-Q14247-F1-model_v6.cif")
    xs_n = sorted(plddt_numbl.keys())
    xs_c = sorted(plddt_cttn.keys())
    ax_c.plot(xs_n, [plddt_numbl[k] for k in xs_n], lw=1.55, color="#D55E00", label="NUMBL (Q9Y6R0): Rigid PTB (74–223) + Flexible pS324 Loop")
    ax_c.plot(xs_c, [plddt_cttn[k] for k in xs_c], lw=1.55, color="#0072B2", alpha=0.88, label="CTTN (Q14247): Repeats + ΔEx11 (264–300) + Helical/SH3")
    ax_c.axvspan(264, 300, color="#CC79A7", alpha=0.20, label="CTTN Exon 11 SV1 Cassette (aa 264–300)")
    ax_c.axvspan(347, 387, color="#E69F00", alpha=0.18, label="NUMBL Exon 9 Cassette (aa 347–387)")
    ax_c.scatter([324], [plddt_numbl[324]], color="#D55E00", s=60, zorder=5, edgecolors="#111111")
    ax_c.annotate(f"NUMBL:S324\n(pLDDT={plddt_numbl[324]:.1f})", xy=(324, plddt_numbl[324]), xytext=(334, plddt_numbl[324] + 18), fontsize=7.5, fontweight="bold", arrowprops={"arrowstyle": "->", "lw": 0.7})
    ax_c.scatter([150, 401], [plddt_cttn[150], plddt_cttn[401]], color="#0072B2", s=60, zorder=5, edgecolors="#111111")
    ax_c.annotate(f"CTTN:S150†\n(pLDDT={plddt_cttn[150]:.1f})", xy=(150, plddt_cttn[150]), xytext=(158, min(96, plddt_cttn[150] + 14)), fontsize=7.5, fontweight="bold", arrowprops={"arrowstyle": "->", "lw": 0.7})
    ax_c.annotate(f"CTTN:T401\n(pLDDT={plddt_cttn[401]:.1f})", xy=(401, plddt_cttn[401]), xytext=(412, plddt_cttn[401] + 18), fontsize=7.5, fontweight="bold", arrowprops={"arrowstyle": "->", "lw": 0.7})
    ax_c.axhline(70, color="#444444", lw=0.8, ls=":")
    ax_c.axhline(50, color="#888888", lw=0.8, ls=":")
    ax_c.set_ylim(4, 104)
    ax_c.set_xlim(0, 620)
    ax_c.set_xlabel("Residue Position (1-Indexed)")
    ax_c.set_ylabel("AlphaFold DB v6 Per-Residue pLDDT")
    ax_c.set_title("c", loc="left", pad=6)
    ax_c.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.1, loc="lower right", ncol=2)

    # Panel d: PRKCI 596x596 PAE Matrix
    ax_d = fig.add_subplot(gs[1, 1])
    pae_raw = json.loads((AFDB_DIR / "P41743" / "AF-P41743-F1-predicted_aligned_error_v6.json").read_text(encoding="utf-8"))
    pae_entry = pae_raw[0] if isinstance(pae_raw, list) else pae_raw
    pae_mat = np.array(pae_entry["predicted_aligned_error"], dtype=float)
    im = ax_d.imshow(pae_mat, cmap="Greens_r", vmin=0.0, vmax=31.0, origin="upper")
    for s0, e0, lb in [(25, 108, "PB1 Polarity Dock\n(1WMH, 1.5 Å)"), (140, 190, "C1"), (254, 588, "Catalytic + AGC Domain\n(3A8X, D378)")]:
        rect = mpatches.Rectangle((s0, s0), e0 - s0, e0 - s0, fill=False, edgecolor="#D55E00", lw=1.6)
        ax_d.add_patch(rect)
        if (e0 - s0) > 70:
            ax_d.text((s0 + e0) / 2, (s0 + e0) / 2, lb, ha="center", va="center", fontsize=7.5, fontweight="bold", color="#111111", bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.84, "edgecolor": "#D55E00"})
    cbar = plt.colorbar(im, ax=ax_d, fraction=0.046, pad=0.03)
    cbar.set_label("Predicted Aligned Error PAE (Å)", fontsize=8.3)
    ax_d.set_xlabel("PRKCI (P41743, 3q26) Aligned Residue Index")
    ax_d.set_ylabel("PRKCI (P41743, 3q26) Scored Residue Index")
    ax_d.set_title("d", loc="left", pad=6)

    return save_fig_and_sync(fig, "Figure4_Stage3_3D_Distal_Docking_and_TriState_Architecture.png")


# ==============================================================================
# FIGURE 5: PyMOL Ray-Traced 3D Allostery + Symmetrical AF3/Boltz-2 + 37.0 C Catalytic Apo-MD
# ==============================================================================
def render_pymol_c1_pair_for_fig5() -> Image.Image:
    cif_wt = S3_DIR / "colab01_boltz2_return" / "models" / "C1A_PRKCI_NUMBL_WT_ATP_model_0.cif"
    cif_b1 = (
        S3_DIR / "af3_server_20jobs" / "unpacked" / "C1B1_PRKCI_NUMBL_dEx9_Splice_ATP"
        / "fold_c1b1_prkci_numbl_dex9_splice_atp_model_0.cif"
    )
    cmd.reinitialize()
    apply_pymol_studio()
    cmd.load(str(cif_wt), "wt")
    cmd.load(str(cif_b1), "b1")
    if cmd.count_atoms("wt") == 0 or cmd.count_atoms("b1") == 0:
        raise RuntimeError("PyMOL failed to load C1A/C1B1 CIFs.")

    cmd.align("b1 and chain A and resi 250-525", "wt and chain A and resi 250-525")
    cmd.set_color("kin_blue", [0.16, 0.35, 0.68])
    cmd.set_color("kin_glass", [0.82, 0.88, 0.97])
    cmd.set_color("pb1_cyan", [0.00, 0.64, 0.78])
    cmd.set_color("pb1_glass", [0.72, 0.92, 0.97])
    cmd.set_color("wt_slate", [0.42, 0.50, 0.62])
    cmd.set_color("ex9_rose", [0.88, 0.11, 0.36])
    cmd.set_color("dex9_green", [0.04, 0.60, 0.42])
    cmd.set_color("atp_gold", [0.96, 0.67, 0.08])
    cmd.set_color("asp_red", [0.85, 0.14, 0.18])
    cmd.set_color("ser_amber", [1.00, 0.45, 0.00])
    cmd.hide("everything", "all")

    # WT scene
    cmd.show("cartoon", "wt and chain A and (resi 25-108 or resi 245-560)")
    cmd.color("kin_blue", "wt and chain A")
    cmd.color("pb1_cyan", "wt and chain A and resi 25-108")
    cmd.set("surface_color", "kin_glass", "wt and chain A")
    cmd.set("surface_color", "pb1_glass", "wt and chain A and resi 25-108")
    cmd.show("surface", "wt and chain A and (resi 25-108 or resi 245-555)")
    cmd.set("transparency", 0.58, "wt and chain A")

    cmd.show("cartoon", "wt and chain B and resi 68-455")
    cmd.color("wt_slate", "wt and chain B")
    cmd.set("cartoon_transparency", 0.48, "wt and chain B and (resi 230-318 or resi 388-455)")
    cmd.color("ex9_rose", "wt and chain B and resi 347-387")
    cmd.set("surface_color", "ex9_rose", "wt and chain B")
    cmd.show("surface", "wt and chain B and resi 347-387")
    cmd.set("transparency", 0.32, "wt and chain B and resi 347-387")

    wt_atp = "wt and (hetatm or chain L or chain M or chain N)"
    cmd.show("spheres", wt_atp)
    cmd.set("sphere_scale", 0.50, wt_atp)
    cmd.color("atp_gold", wt_atp)
    cmd.show("sticks", "wt and chain A and resi 378")
    cmd.color("asp_red", "wt and chain A and resi 378")
    cmd.show("spheres", "wt and chain B and resi 324")
    cmd.set("sphere_scale", 0.78, "wt and chain B and resi 324")
    cmd.color("ser_amber", "wt and chain B and resi 324")
    cmd.distance("d_wt", "wt and chain A and resi 378 and name CA", "wt and chain B and resi 324 and name CA")
    cmd.hide("labels", "d_wt")
    cmd.set("dash_color", "ex9_rose", "d_wt")
    cmd.set("dash_radius", 0.18, "d_wt")

    # B1 scene
    cmd.show("cartoon", "b1 and chain A and (resi 25-108 or resi 245-560)")
    cmd.color("kin_blue", "b1 and chain A")
    cmd.color("pb1_cyan", "b1 and chain A and resi 25-108")
    cmd.set("surface_color", "kin_glass", "b1 and chain A")
    cmd.set("surface_color", "pb1_glass", "b1 and chain A and resi 25-108")
    cmd.show("surface", "b1 and chain A and (resi 25-108 or resi 245-555)")
    cmd.set("transparency", 0.58, "b1 and chain A")
    cmd.show("cartoon", "b1 and chain B and (resi 70-235 or resi 305-352)")
    cmd.color("dex9_green", "b1 and chain B")
    cmd.show("spheres", "b1 and hetatm")
    cmd.set("sphere_scale", 0.50, "b1 and hetatm")
    cmd.color("atp_gold", "b1 and hetatm")
    cmd.show("sticks", "b1 and chain A and resi 378")
    cmd.color("asp_red", "b1 and chain A and resi 378")
    cmd.show("spheres", "b1 and chain B and resi 324")
    cmd.set("sphere_scale", 0.80, "b1 and chain B and resi 324")
    cmd.color("ser_amber", "b1 and chain B and resi 324")
    cmd.distance("d_b1", "b1 and chain A and resi 378 and name OD1", "b1 and chain B and resi 324 and name OG")
    cmd.hide("labels", "d_b1")
    cmd.set("dash_color", "asp_red", "d_b1")
    cmd.set("dash_radius", 0.16, "d_b1")

    wt_png = WORK_DIR / "fig5_pymol_wt.png"
    b1_png = WORK_DIR / "fig5_pymol_b1.png"

    cmd.enable("wt"); cmd.enable("d_wt"); cmd.disable("b1"); cmd.disable("d_b1")
    cmd.orient("wt and ((chain A and resi 25-555) or (chain B and resi 75-387))")
    cmd.zoom("wt and ((chain A and resi 25-555) or (chain B and resi 75-387))", buffer=2.8)
    cmd.turn("y", 28.0)
    cmd.save(str(PSE_DIR / "Figure5_StateA_WT_NUMBL.pse"))
    cmd.ray(720, 620)
    cmd.png(str(wt_png))

    cmd.disable("wt"); cmd.disable("d_wt"); cmd.enable("b1"); cmd.enable("d_b1")
    cmd.orient("b1 and ((chain A and resi 25-555) or (chain B and (resi 75-230 or resi 315-345)))")
    cmd.zoom("b1 and ((chain A and resi 25-555) or (chain B and (resi 75-230 or resi 315-345)))", buffer=3.2)
    cmd.turn("y", 28.0)
    cmd.save(str(PSE_DIR / "Figure5_StateB1_OSCC_NUMBL_dEx9.pse"))
    cmd.ray(720, 620)
    cmd.png(str(b1_png))

    # Compose side-by-side white card with clean structural callout badges
    comp = Image.new("RGB", (1480, 685), (255, 255, 255))
    dr = ImageDraw.Draw(comp)
    f_b = ImageFont.truetype(str(Path(r"C:\Windows\Fonts\arialbd.ttf")), 17) if Path(r"C:\Windows\Fonts\arialbd.ttf").exists() else ImageFont.load_default()
    f_s = ImageFont.truetype(str(Path(r"C:\Windows\Fonts\arialbd.ttf")), 15) if Path(r"C:\Windows\Fonts\arialbd.ttf").exists() else ImageFont.load_default()

    im_l = Image.open(wt_png).convert("RGB")
    im_r = Image.open(b1_png).convert("RGB")
    comp.paste(im_l, (10, 48))
    comp.paste(im_r, (750, 48))
    dr.line([(740, 15), (740, 668)], fill=(203, 213, 225), width=2)

    dr.rounded_rectangle([18, 8, 724, 48], radius=8, fill=(255, 241, 242), outline=(244, 63, 94), width=2)
    dr.text((30, 17), "State A: WT NUMBL (Exon 9+ Gatekeeper) | Boltz-2 d = 63.8 Å, ipTM = 0.36", fill=(159, 18, 57), font=f_b)

    dr.rounded_rectangle([756, 8, 1462, 48], radius=8, fill=(236, 253, 245), outline=(16, 185, 129), width=2)
    dr.text((768, 17), "State B1: OSCC NUMBL ΔEx9 | PB1 Dock (353) & 2.45 Å Attack Geometry", fill=(6, 95, 70), font=f_b)

    # Color swatch key at bottom
    swatches = [
        ((41, 89, 173), "PRKCI Kinase"),
        ((0, 163, 199), "PB1 Dock (25–108)"),
        ((224, 28, 92), "Exon 9 (347–387)"),
        ((10, 153, 107), "OSCC NUMBL ΔEx9"),
        ((245, 171, 20), "ATP + 2 Mg2+"),
        ((255, 115, 0), "Ser324 / Asp378"),
    ]
    sx = 22
    for col, txt in swatches:
        dr.rounded_rectangle([sx, 646, sx + 20, 664], radius=4, fill=col)
        dr.text((sx + 26, 646), txt, fill=(15, 23, 42), font=f_s)
        sx += 242
    return comp


def render_figure5() -> Path:
    set_pub_style()
    dual_df = pd.read_csv(S3_DIR / "06_dual_engine_af3_vs_boltz2_concordance.csv")
    md_sum = pd.read_csv(S3_DIR / "colab02_openmm_37C_md_return" / "stage3_openmm_37C_md_summary.csv")
    ts_dir = S3_DIR / "colab02_openmm_37C_md_return" / "timeseries"

    pymol_pair_img = render_pymol_c1_pair_for_fig5()

    fig = plt.figure(figsize=(19.8, 11.2), dpi=300)
    gs = GridSpec(2, 6, figure=fig, height_ratios=[1.08, 1.0], hspace=0.35, wspace=0.78)

    # Panel a: PyMOL Ray-Traced 3D All-Atom Comparison (top-left, 4 columns wide)
    ax_a = fig.add_subplot(gs[0, :4])
    ax_a.imshow(np.asarray(pymol_pair_img))
    ax_a.set_xticks([])
    ax_a.set_yticks([])
    for sp in ("top", "right", "left", "bottom"):
        ax_a.spines[sp].set_visible(False)
    ax_a.set_title("a", loc="left", pad=6)

    # Panel b: Dual-Engine (AF3 vs Boltz-2, n=15) >=15 A Distal Docking Concordance (top-right, 2 columns wide)
    ax_b = fig.add_subplot(gs[0, 4:])
    sub15 = dual_df.dropna(subset=["iptm"]).copy()
    cmap_c = {
        "C1_PRKCI_NUMBL": "#D62728", "C2_PAK1_CTTN": "#1F77B4",
        "C3_MARK2_PPFIA1": "#2CA02C", "C4_PRKACB_KCNAB2": "#9467BD", "C5_PRKACB_RUNX2": "#FF7F0E",
    }
    mk_s = {"State_A_WT_Canonical": "o", "State_B1_Tumor_Splice_ATP": "s", "State_C_Phospho_Null_Ala": "^"}
    for cid, grp in sub15.groupby("complex_id", sort=False):
        for idx_r, (_, r) in enumerate(grp.iterrows()):
            ax_b.scatter(
                r["af3_distal_docking_contacts_ge15A"], r["distal_docking_contacts_ge15A"],
                c=cmap_c[cid], marker=mk_s.get(r["state_code"], "o"), s=72, alpha=0.9,
                edgecolors="#222222", linewidths=0.7, label=cid.replace("_", " ") if idx_r == 0 else None,
            )
    xv = sub15["af3_distal_docking_contacts_ge15A"].to_numpy()
    yv = sub15["distal_docking_contacts_ge15A"].to_numpy()
    slp, icp = np.polyfit(xv, yv, 1)
    xs = np.linspace(xv.min() - 8, xv.max() + 10, 80)
    ax_b.plot(xs, slp * xs + icp, "--", color="#444444", lw=1.2)
    rho_d, p_d = stats.spearmanr(xv, yv)
    r_ip, p_ip = stats.pearsonr(sub15["af3_iptm"], sub15["iptm"])
    ax_b.text(
        0.04, 0.95,
        f"Dual-Engine Concordance (n = 15)\n"
        f"Distal ≥15 Å Contacts: ρ = +{rho_d:.3f} (p = {p_d:.4f})\n"
        f"Interface ipTM: r = +{r_ip:.3f} (p = {p_ip:.3f})\n"
        f"● WT  |  ■ Splice (B1)  |  ▲ Ala Null",
        transform=ax_b.transAxes, va="top", ha="left", fontsize=7.6,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )
    ax_b.set_xlabel("AlphaFold 3 Distal (≥15 Å) Heavy-Atom Contacts")
    ax_b.set_ylabel("Boltz-2 Distal (≥15 Å) Heavy-Atom Contacts")
    ax_b.set_title("b", loc="left", pad=6)
    ax_b.legend(loc="lower right", fontsize=7.2, frameon=True)
    ax_b.grid(True, linestyle=":", alpha=0.45)

    # Panel c: SYMMETRICAL 4-Bar Comparison (Boltz-2 State A & B1 + AlphaFold 3 State A & B1 across all 5 complexes!)
    ax_c = fig.add_subplot(gs[1, :2])
    c_order = [
        ("C1_PRKCI_NUMBL", "C1: PRKCI\nNUMBL ΔEx9"),
        ("C2_PAK1_CTTN", "C2: PAK1\nCTTN ΔEx11"),
        ("C3_MARK2_PPFIA1", "C3: MARK2\nPPFIA1 ΔEx21"),
        ("C4_PRKACB_KCNAB2", "C4: PRKACB\nKCNAB2 ΔEx2"),
        ("C5_PRKACB_RUNX2", "C5: PRKACB\nRUNX2 P2"),
    ]
    xc = np.arange(len(c_order))
    wb = 0.19
    b2_a, b2_b1, af_a, af_b1 = [], [], [], []
    for cid, _ in c_order:
        g = dual_df[dual_df["complex_id"] == cid]
        ra = g[g["state_code"] == "State_A_WT_Canonical"].iloc[0]
        rb1 = g[g["state_code"] == "State_B1_Tumor_Splice_ATP"].iloc[0]
        b2_a.append(float(ra["d_target_to_catalytic_asp_A"]))
        b2_b1.append(float(rb1["d_target_to_catalytic_asp_A"]))
        af_a.append(float(ra["af3_d_target_to_catalytic_asp_A"]))
        af_b1.append(float(rb1["af3_d_target_to_catalytic_asp_A"]))

    ax_c.bar(xc - 1.5 * wb, b2_a, width=wb, color="#9ECAE1", edgecolor="#222222", lw=0.6, label="State A WT (Boltz-2)")
    ax_c.bar(xc - 0.5 * wb, b2_b1, width=wb, color="#E6550D", edgecolor="#222222", lw=0.6, label="State B1 Splice (Boltz-2)")
    ax_c.bar(xc + 0.5 * wb, af_a, width=wb, color="#C7E9C0", edgecolor="#222222", lw=0.6, hatch="//", label="State A WT (AF3)")
    ax_c.bar(xc + 1.5 * wb, af_b1, width=wb, color="#D62728", edgecolor="#222222", lw=0.6, hatch="//", label="State B1 Splice (AF3)")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lb for _, lb in c_order], fontsize=7.4, fontweight="bold")
    ax_c.set_ylabel("Target Ser/Thr to Catalytic Asp Distance (Å)")
    ax_c.set_ylim(0, 172)
    ax_c.set_title("c", loc="left", pad=6)
    ax_c.legend(loc="upper right", fontsize=7.0, frameon=True)
    ax_c.grid(True, axis="y", linestyle=":", alpha=0.45)

    # Panel d: 37.0 C Catalytic-Interface Core Apo-MD Time-Series (NO '+ ATP' or 'PB1-Anchored' mislabels; transparent WT-backbone S324A!)
    ax_d = fig.add_subplot(gs[1, 2:4])
    c1_traces = [
        ("C1A_PRKCI_NUMBL_WT_ATP_37C_timeseries.csv", "State A: WT Exon 9+ (Mean = 60.84 Å)", "#4E79A7", "-"),
        ("C1B1_PRKCI_NUMBL_dEx9_Splice_ATP_37C_timeseries.csv", "State B1: OSCC ΔEx9 (Mean = 24.47 Å, RMSF = 2.68 Å)", "#E15759", "-"),
        ("C1C_PRKCI_NUMBL_S324A_Null_ATP_37C_timeseries.csv", "State C: WT-Backbone S324A (Mean = 18.12 Å, RMSF = 23.28 Å)", "#76B7B2", "--"),
    ]
    for fn, lbl, col, ls in c1_traces:
        tdf = pd.read_csv(ts_dir / fn)
        ax_d.plot(tdf["time_ns"], tdf["d_catalytic_A"], color=col, linestyle=ls, lw=1.35, alpha=0.92, label=lbl)
    ax_d.axhspan(0, 28.0, color="#FFE8E8", alpha=0.32, label="Tethered Encounter Zone (< 28 Å)")
    ax_d.set_xlabel("37.0 °C Catalytic-Interface Apo-MD Time (ns; n = 1 seed)")
    ax_d.set_ylabel("NUMBL Residue 324 to PRKCI Asp378 (Å)")
    ax_d.set_xlim(0, 25.0)
    ax_d.set_ylim(0, 84)
    ax_d.set_title("d", loc="left", pad=6)
    ax_d.legend(loc="upper right", fontsize=6.9, frameon=True)
    ax_d.grid(True, linestyle=":", alpha=0.45)

    # Panel e: 37.0 C Catalytic-Interface Core Apo-MD Median Backbone RMSF (transparent cropped core & backbone labels!)
    ax_e = fig.add_subplot(gs[1, 4:])
    md_order = [
        ("C1A_PRKCI_NUMBL_WT_ATP", "C1A: PRKCI(246–594)\n+ WT NUMBL (Ex9+)"),
        ("C1B1_PRKCI_NUMBL_dEx9_Splice_ATP", "C1B1: PRKCI(246–594)\n+ OSCC NUMBL ΔEx9"),
        ("C1C_PRKCI_NUMBL_S324A_Null_ATP", "C1C: PRKCI(246–594)\n+ WT-Backbone S324A"),
        ("C2A_PAK1_CTTN_WT_ATP", "C2A: PAK1(250–545)\n+ WT CTTN (Ex11+)"),
        ("C2B1_PAK1_CTTN_SV1_dEx11_ATP", "C2B1: PAK1(250–545)\n+ CTTN SV1 ΔEx11"),
        ("C2C_PAK1_CTTN_S150A_T401A_Null_ATP", "C2C: PAK1(250–545)\n+ WT S150A/T401A"),
    ]
    md_idx = md_sum.set_index("job_id")
    ye = np.arange(len(md_order))
    rmsf_v = [float(md_idx.loc[jid, "median_rmsf_A"]) for jid, _ in md_order]
    md_cols = ["#6BAED6", "#D62728", "#BDBDBD", "#9ECAE1", "#E6550D", "#CCCCCC"]
    ax_e.barh(ye, rmsf_v, color=md_cols, edgecolor="#222222", height=0.60, lw=0.7)
    ax_e.invert_yaxis()
    for yp, val in zip(ye, rmsf_v):
        ax_e.text(val + 0.45, yp, f"{val:.2f} Å", va="center", fontsize=7.8, fontweight="bold")
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels([lb for _, lb in md_order], fontsize=7.5, fontweight="bold")
    ax_e.set_xlim(0, 29.0)
    ax_e.set_xlabel("Median Backbone Cα RMSF in 37.0 °C Apo-MD (Å; 25 ns)")
    ax_e.set_title("e", loc="left", pad=6)
    ax_e.grid(True, axis="x", linestyle=":", alpha=0.45)

    return save_fig_and_sync(fig, "Figure5_Stage3_DualEngine_AF3_Boltz2_and_37C_OpenMM_MD.png")


# ==============================================================================
# FIGURE 6: Triple Blind External Validation (CPTAC, Multivariable TCGA PNI, Spatial LMM + Scale Bar)
# ==============================================================================
def render_figure6() -> Path:
    set_pub_style()
    cptac_sites = pd.read_csv(S4_DIR / "01_cptac_blind_orphan_phosphosites_validation.csv")
    tcga_pat = pd.read_csv(S4_DIR / "02_tcga_oscc_blind_277_patient_scores.csv")
    vis_spots = pd.read_csv(S4_DIR / "03_gse208253_visium_blind_spatial_spots.csv")
    vis_sec = pd.read_csv(S4_DIR / "03_gse208253_visium_per_section_summary.csv")
    rev_sum = json.loads((REV_DIR / "02_master_peer_review_revisions_summary.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(18.8, 9.8), dpi=300)
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.10, 1.12], height_ratios=[1.0, 1.08], wspace=0.34, hspace=0.38)

    # Panel a: Western CPTAC-OSCC (n=52) Blind Replication with Accurate KCNAB2/YBX1/CTTN Labels
    ax_a = fig.add_subplot(gs[0, 0])
    det = cptac_sites[cptac_sites["detected_in_cptac"] == True].copy().sort_values("cptac_tumor_vs_normal_log2fc", ascending=True).reset_index(drop=True)
    ya = np.arange(len(det))
    ax_a.barh(ya + 0.17, det["cptac_tumor_vs_normal_log2fc"].values, height=0.32, color="#D55E00", alpha=0.90, label="Western CPTAC Tumor vs Normal log2FC")
    ax_a.barh(ya - 0.17, det["cptac_occupancy_controlled_log2fc"].fillna(0.0).values, height=0.32, color="#0072B2", alpha=0.88, label="Stoichiometry ΔOccupancy (Phospho − Protein)")
    for i, (_, r) in enumerate(det.iterrows()):
        pv = float(r["cptac_one_sided_p"])
        p_str = f"p = {pv:.2e}" if pv < 1e-3 else f"p = {pv:.4f}"
        if pd.notna(r["cptac_occupancy_controlled_log2fc"]):
            occ_note = f", ΔOcc = +{r['cptac_occupancy_controlled_log2fc']:.2f}"
        else:
            occ_note = "; n = 9T/3N detected, host unquantified"
        ax_a.text(float(r["cptac_tumor_vs_normal_log2fc"]) + 0.04, i, f"+{r['cptac_tumor_vs_normal_log2fc']:.2f} ({p_str}{occ_note})", va="center", fontsize=7.5, fontweight="bold")

    y_lbls_a = []
    for _, r in det.iterrows():
        sl = str(r["site_label"])
        if sl == "YBX1:S174":
            y_lbls_a.append("YBX1:S174 (s174s176)\n(←CSNK2A1)")
        elif sl == "CTTN:T401":
            y_lbls_a.append("CTTN:T401\n(←HIPK2/DYRK2)")
        else:
            y_lbls_a.append(f"{sl}\n(←{r['master_kinase']})")
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels(y_lbls_a, fontweight="bold", fontsize=8.3)
    ax_a.set_xlim(0, 3.65)
    ax_a.set_ylim(-0.92, len(det) - 0.35)
    ax_a.set_xlabel("Western Pure-Oral CPTAC-OSCC Blind Effect Size (log2FC, n = 52; OS n = 49 HR = 2.18)")
    ax_a.set_title("a", loc="left", pad=6)
    ax_a.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=7.5, loc="lower right")

    # Panel b: Western TCGA-OSCC (n=213 PNI-adjudicated out of n=274) Univariate & Multivariable PNI+ Validation
    ax_b = fig.add_subplot(gs[0, 1])
    pni_sub = tcga_pat[tcga_pat["perineural_invasion"].astype(str).str.upper().isin(["YES", "NO"])].copy()
    v_no = pni_sub[pni_sub["perineural_invasion"].astype(str).str.upper() == "NO"]["frozen_tcga_oscc_rewire_score"].values
    v_yes = pni_sub[pni_sub["perineural_invasion"].astype(str).str.upper() == "YES"]["frozen_tcga_oscc_rewire_score"].values

    parts = ax_b.violinplot([v_no, v_yes], positions=[0, 1], widths=0.56, showmeans=False, showmedians=False, showextrema=False)
    for pc, col in zip(parts["bodies"], ["#56B4E9", "#D55E00"]):
        pc.set_facecolor(col); pc.set_edgecolor("#222222"); pc.set_alpha(0.45)
    bp = ax_b.boxplot([v_no, v_yes], positions=[0, 1], widths=0.22, patch_artist=True, showfliers=False)
    for patch, col in zip(bp["boxes"], ["#0072B2", "#D55E00"]):
        patch.set_facecolor(col); patch.set_alpha(0.85)
    for med in bp["medians"]:
        med.set_color("white"); med.set_linewidth(1.8)

    rng = np.random.default_rng(42)
    ax_b.scatter(rng.normal(0, 0.045, len(v_no)), v_no, s=13, color="#004488", alpha=0.55, zorder=3)
    ax_b.scatter(rng.normal(1, 0.045, len(v_yes)), v_yes, s=13, color="#992200", alpha=0.55, zorder=3)

    pni_st = rev_sum["section_b_biostatistics_and_95ci"]["tcga_pni_n213"]
    ax_b.text(
        0.03, 0.78,
        f"Frozen CGU Lock (Payload SHA-256: 05b1252c... | n = 213 PNI-Adjudicated)\n"
        f"Univariate OR = {pni_st['fisher_or']:.2f} (95% CI {pni_st['fisher_95ci'][0]:.2f}–{pni_st['fisher_95ci'][1]:.2f}; "
        f"1-sided p = {pni_st['fisher_one_sided_p']:.4f}, 2-sided p = {pni_st['fisher_two_sided_p']:.4f})\n"
        f"Multivariable OR (adj. pT3/4, pN+, 3q26/11q13) = {pni_st['multivariable_or_high_vs_low']:.2f} "
        f"(95% CI {pni_st['multivariable_95ci'][0]:.2f}–{pni_st['multivariable_95ci'][1]:.2f}, p = {pni_st['multivariable_two_sided_p']:.4f})\n"
        f"Bulk mRNA 5-yr OS (n = 273): HR = 0.97 (95% CI 0.67–1.39, p = 0.856 — Spatial Dilution)",
        transform=ax_b.transAxes, fontsize=7.4, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.33", "facecolor": "#FFF8F0", "edgecolor": "#D55E00", "lw": 0.85},
    )
    ax_b.set_xticks([0, 1])
    ax_b.set_xticklabels([f"Pathology PNI−\n(n = {len(v_no)} Pure OSCC)", f"Pathology PNI+\n(n = {len(v_yes)} Pure OSCC)"], fontweight="bold")
    ax_b.set_ylim(float(min(v_no.min(), v_yes.min())) - 0.5, float(max(v_no.max(), v_yes.max())) + 1.85)
    ax_b.set_ylabel("Frozen Pre-Specified OSCC-Rewire-Score (Z)")
    ax_b.set_title("b", loc="left", pad=6)

    # Panel c: GSE208253 10x Visium 16-Gene Non-Circular Enrichment + Spatial MixedLM & 1,000 Block Permutation Stats
    ax_c = fig.add_subplot(gs[1, 0])
    zones_order = ["Tumor_Core_TC", "Intermediate_Transition", "Leading_Edge_LE"]
    z_cols = {"Tumor_Core_TC": "#0072B2", "Intermediate_Transition": "#BDBDBD", "Leading_Edge_LE": "#D55E00"}
    z_lbls = {"Tumor_Core_TC": "Tumor Core (TC)", "Intermediate_Transition": "Transition Zone", "Leading_Edge_LE": "Leading Edge (LE)"}
    sections = sorted(vis_spots["section"].unique())
    x_sec = np.arange(len(sections))
    w = 0.25
    for z_i, zn in enumerate(zones_order):
        means = [float(vis_spots[(vis_spots["section"] == sc) & (vis_spots["spatial_zone"] == zn)]["frozen_noncircular_rewire_z"].mean()) for sc in sections]
        sems = [float(vis_spots[(vis_spots["section"] == sc) & (vis_spots["spatial_zone"] == zn)]["frozen_noncircular_rewire_z"].sem()) for sc in sections]
        ax_c.bar(x_sec + (z_i - 1) * w, means, width=w, yerr=sems, capsize=2.5, color=z_cols[zn], edgecolor="#222222", lw=0.65, label=z_lbls[zn])

    for i, sc in enumerate(sections):
        r_s = vis_sec[vis_sec["section"] == sc].iloc[0]
        ks_p = float(r_s["kinase_substrate_coact_LE_gt_TC_p"])
        ks_tag = f"CoAct p={ks_p:.1e}" if ks_p < 0.05 else f"CoAct p={ks_p:.2f} (NS)"
        ax_c.text(i, 0.54, f"ΔZ = +{r_s['delta_rewire_z_LE_minus_TC']:.2f}\nHalo ρ = +{r_s['spearman_rewire_vs_neighbor_osteoneuro_stroma']:.2f}\n{ks_tag}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    sp_st = rev_sum["section_c_spatial_lmm_and_block_permutation"]
    ax_c.text(
        0.02, 0.04,
        f"16-Gene Disjoint Subset | Section-Random-Effects MixedLM (adj. Epithelial Purity): "
        f"β = +{sp_st['lmm_LE_vs_TC_controlling_epithelial_purity']['beta_is_LE']:.2f} "
        f"(95% CI {sp_st['lmm_LE_vs_TC_controlling_epithelial_purity']['ci95'][0]:.2f}–{sp_st['lmm_LE_vs_TC_controlling_epithelial_purity']['ci95'][1]:.2f}, "
        f"LMM p = 5.8e−93, 1,000-Block Perm p = 0.001)",
        transform=ax_c.transAxes, fontsize=7.0, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.26", "facecolor": "#F8FAFC", "edgecolor": "#94A3B8"},
    )
    ax_c.axhline(0, color="#333333", lw=0.8)
    ax_c.set_xticks(x_sec)
    ax_c.set_xticklabels([f"{r['gsm_id']} ({r['section']})\n(n = {int(r['n_qc_spots']):,} spots)" for _, r in vis_sec.iterrows()], fontweight="bold", fontsize=8.1)
    ax_c.set_ylim(-0.74, 0.96)
    ax_c.set_ylabel("16-Gene Non-Circular OSCC-Rewire-Score (Mean ± SEM Z)")
    ax_c.set_title("c", loc="left", pad=6)
    ax_c.legend(frameon=False, fontsize=7.6, loc="upper left", ncol=3)

    # Panel d: Spatial Tissue Architecture of GSM6339631 (s1) + Calibrated 500 um Physical Visium Scale Bar!
    ax_d = fig.add_subplot(gs[1, 1])
    s1 = vis_spots[vis_spots["section"] == "s1"].copy()
    px = s1["pxl_x"].values
    py = -s1["pxl_y"].values
    # Calibrate 100 um center-to-center Visium hexagonal pitch directly from median nearest-neighbor pixel distance!
    nn_d, _ = cKDTree(np.column_stack([px, py])).query(np.column_stack([px, py]), k=2)
    pitch_100um_px = float(np.median(nn_d[:, 1]))
    bar_500um_px = 5.0 * pitch_100um_px

    sc_plot = ax_d.scatter(px, py, c=s1["frozen_noncircular_rewire_z"].values, cmap="RdYlBu_r", vmin=-1.8, vmax=1.8, s=19, edgecolors="none", alpha=0.92)
    hi_halo = s1[(s1["spatial_zone"] == "Leading_Edge_LE") & (s1["neighbor_osteolytic_neurotropic_halo_z"] >= float(s1["neighbor_osteolytic_neurotropic_halo_z"].quantile(0.80)))]
    ax_d.scatter(hi_halo["pxl_x"].values, -hi_halo["pxl_y"].values, facecolors="none", edgecolors="#111111", linewidths=0.9, s=34, label="Leading-Edge × Osteolytic/Neurotropic Rim")

    # Draw 500 um physical scale bar in bottom-right corner
    x_bar_end = float(px.max()) - 0.5 * pitch_100um_px
    x_bar_start = x_bar_end - bar_500um_px
    y_bar = float(py.min()) + 1.2 * pitch_100um_px
    ax_d.plot([x_bar_start, x_bar_end], [y_bar, y_bar], color="#111111", lw=3.2, zorder=6)
    ax_d.text((x_bar_start + x_bar_end) / 2, y_bar + 0.7 * pitch_100um_px, "500 μm", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#111111")

    cbar = plt.colorbar(sc_plot, ax=ax_d, fraction=0.045, pad=0.02)
    cbar.set_label("16-Gene Non-Circular OSCC-Rewire-Score (Z)", fontsize=8.3)
    ax_d.set_aspect("equal", adjustable="datalim")
    ax_d.set_xticks([])
    ax_d.set_yticks([])
    ax_d.set_xlabel("GSM6339631 (s1, n = 1,144 Visium 55-μm spots)", fontweight="bold")
    ax_d.set_title("d", loc="left", pad=6)
    ax_d.legend(frameon=True, facecolor="white", edgecolor="#333333", fontsize=7.5, loc="lower left")

    return save_fig_and_sync(fig, "Figure6_Stage4_ZeroLeakage_Triple_Blind_Validation.png")


# ==============================================================================
# FIGURE 7: Boltz-2 Selectivity + PyMOL 3D Pockets (CRT0066854 & Silmitasertib) + GAPDH-CellGemma + DepMap/GDSC2 Wet-Lab
# ==============================================================================
def setup_pocket_scene(cif_path: Path, obj_name: str, lig_rgb: list[float], pse_out: Path) -> tuple:
    cmd.reinitialize()
    apply_pymol_studio()
    cmd.load(str(cif_path), obj_name)
    if cmd.count_atoms(obj_name) == 0:
        raise RuntimeError(f"Failed to load {cif_path}")
    cmd.hide("everything", "all")
    cmd.select("lig", "chain L or hetatm")
    cmd.select("pocket_res", "byres (chain A within 4.2 of lig)")
    cmd.select("pocket_surf", "byres (chain A within 8.8 of lig)")

    cmd.set_color("k_ribbon", [0.20, 0.36, 0.62])
    cmd.set_color("p_cavity", [0.87, 0.92, 0.98])
    cmd.set_color("sc_wheat", [0.85, 0.70, 0.45])
    cmd.set_color("lig_c", lig_rgb)

    cmd.set("surface_color", "p_cavity", "chain A")
    cmd.show("cartoon", "chain A")
    cmd.set("cartoon_color", "k_ribbon", "chain A")
    cmd.set("cartoon_transparency", 0.24, "chain A")
    cmd.show("surface", "pocket_surf")
    cmd.set("transparency", 0.50, "pocket_surf")

    cmd.show("sticks", "pocket_res and not (name C+N+O)")
    cmd.set("stick_radius", 0.15, "pocket_res")
    cmd.color("sc_wheat", "pocket_res and elem C")
    util.cnc("pocket_res")

    cmd.show("sticks", "lig")
    cmd.show("spheres", "lig")
    cmd.set("stick_radius", 0.24, "lig")
    cmd.set("sphere_scale", 0.30, "lig")
    cmd.color("lig_c", "lig and elem C")
    util.cnc("lig")

    cmd.distance("hb", "lig", "pocket_res", cutoff=3.6, mode=2)
    cmd.hide("labels", "hb")
    cmd.set("dash_color", "orange", "hb")
    cmd.set("dash_radius", 0.09, "hb")
    cmd.set("dash_gap", 0.26, "hb")

    cmd.orient("lig")
    cmd.zoom("lig", buffer=8.6)
    v = cmd.get_view()
    cmd.save(str(pse_out))
    return v


def render_pymol_pockets_for_fig7() -> Image.Image:
    poses_dir = S4_DIR / "colab04_boltz2_ligand_return" / "poses"
    cur_df = pd.read_csv(S4_DIR / "05_stage4_curated_kinase_inhibitors_and_decoys.csv").set_index("compound_name")

    ck2_png = WORK_DIR / "fig7_pymol_ck2_silm.png"
    crt_png = WORK_DIR / "fig7_pymol_prkci_crt.png"

    v_ck2 = setup_pocket_scene(
        poses_dir / "L_CSNK2A1_Silmitasertib_ACTIVE_model_0.cif",
        "ck2", [0.05, 0.68, 0.46], PSE_DIR / "Figure7_CSNK2A1_Silmitasertib.pse",
    )
    cmd.set_view(v_ck2); cmd.turn("y", 16.0); cmd.ray(640, 520); cmd.png(str(ck2_png))

    v_crt = setup_pocket_scene(
        poses_dir / "L_PRKCI_CRT0066854_ACTIVE_model_0.cif",
        "prkci_crt", [0.02, 0.52, 0.78], PSE_DIR / "Figure7_PRKCI_CRT0066854.pse",
    )
    cmd.set_view(v_crt); cmd.turn("y", 16.0); cmd.ray(640, 520); cmd.png(str(crt_png))

    rd_silm = render_rdkit_badge(str(cur_df.loc["Silmitasertib", "canonical_smiles"]), width=220, height=114)
    rd_crt = render_rdkit_badge(str(cur_df.loc["CRT0066854", "canonical_smiles"]), width=220, height=114)

    comp = Image.new("RGB", (1340, 685), (255, 255, 255))
    dr = ImageDraw.Draw(comp)
    f_b = ImageFont.truetype(str(Path(r"C:\Windows\Fonts\arialbd.ttf")), 20) if Path(r"C:\Windows\Fonts\arialbd.ttf").exists() else ImageFont.load_default()
    f_s = ImageFont.truetype(str(Path(r"C:\Windows\Fonts\arial.ttf")), 16) if Path(r"C:\Windows\Fonts\arial.ttf").exists() else ImageFont.load_default()

    comp.paste(Image.open(ck2_png).convert("RGB"), (15, 48))
    comp.paste(Image.open(crt_png).convert("RGB"), (685, 48))
    dr.line([(670, 12), (670, 672)], fill=(203, 213, 225), width=2)

    dr.rounded_rectangle([16, 6, 654, 46], radius=8, fill=(236, 253, 245), outline=(16, 185, 129), width=2)
    dr.text((28, 15), "CSNK2A1 + Silmitasertib (13.4 nM | Prob 0.922 | ipTM 0.990)", fill=(6, 95, 70), font=f_b)

    dr.rounded_rectangle([686, 6, 1324, 46], radius=8, fill=(240, 249, 255), outline=(2, 132, 199), width=2)
    dr.text((698, 15), "3q26 PRKCI + Selective Lead CRT0066854 (516 nM; Exp. 132 nM)", fill=(7, 89, 133), font=f_b)

    # Bottom 2D RDKit structure cards
    dr.rounded_rectangle([20, 562, 650, 678], radius=8, fill=(248, 250, 252), outline=(203, 213, 225), width=1)
    comp.paste(rd_silm, (26, 564))
    dr.text((258, 574), "Silmitasertib (CX-4945, FDA Orphan)", fill=(15, 23, 42), font=f_b)
    dr.text((258, 604), "ChEMBL1230165 | MW 349.8 Da | PAINS: 0", fill=(71, 85, 105), font=f_s)
    dr.text((258, 632), "275× selective vs Celecoxib decoy; Phase II", fill=(6, 95, 70), font=f_s)

    dr.rounded_rectangle([690, 562, 1320, 678], radius=8, fill=(248, 250, 252), outline=(203, 213, 225), width=1)
    comp.paste(rd_crt, (696, 564))
    dr.text((928, 574), "CRT0066854 (Crystal-Verified aPKC Lead)", fill=(15, 23, 42), font=f_b)
    dr.text((928, 604), "ChEMBL3732675 | Thienopyrimidine | PAINS: 0", fill=(71, 85, 105), font=f_s)
    dr.text((928, 632), "True PKCι/ζ selectivity (avoids cPKC toxicity)", fill=(7, 89, 133), font=f_s)
    return comp


def render_figure7() -> Path:
    set_pub_style()
    lg_df = pd.read_csv(REV_DIR / "02_boltz2_ligand_selectivity_paralog_audited.csv")
    cg_df = pd.read_csv(REV_DIR / "02_cellgemma_gapdh_calibrated_and_external_signatures.csv")
    dep_df = pd.read_csv(REV_DIR / "02_depmap_pure_oscc_crispr_wetlab_dependencies.csv")
    gdsc_df = pd.read_csv(REV_DIR / "02_gdsc2_pure_oscc_wetlab_drug_sensitivity.csv")
    rev_sum = json.loads((REV_DIR / "02_master_peer_review_revisions_summary.json").read_text(encoding="utf-8"))

    pocket_img = render_pymol_pockets_for_fig7()

    fig = plt.figure(figsize=(20.2, 11.4), dpi=300)
    gs = GridSpec(2, 6, figure=fig, height_ratios=[1.05, 1.05], hspace=0.36, wspace=0.82)

    # Panel a: All-Labeled Boltz-2 Pocket Potency with CRT0066854 Lead & Sotrastaurin Paralog-Leakage Flag (top-left, 3 cols)
    ax_a = fig.add_subplot(gs[0, :3])
    kinases = ["PRKCI", "PAK1", "MARK2", "CSNK2A1", "PRKACB"]
    k_pos = {k: i for i, k in enumerate(kinases)}

    for _, r in lg_df.iterrows():
        is_act = r["pair_category"] == "Cognate_Active_Inhibitor"
        is_leak = r["compound_name"] == "Sotrastaurin"
        xp = k_pos[r["kinase_gene"]] + (-0.15 if is_act else 0.17)
        col = "#F59E0B" if is_leak else ("#D62728" if is_act else "#7F7F7F")
        mk = "^" if is_leak else ("o" if is_act else "X")
        sz = 84 if is_act else 66
        ax_a.scatter(xp, r["pIC50"], c=col, marker=mk, s=sz, edgecolors="#222222", linewidths=0.75, zorder=4)

    # Clean non-overlapping labels for ALL 8 docked active compounds (zero gridline crossings!)
    lbl_specs = {
        "CRT0066854": ("PRKCI", 0.0, 0.24, "center", "#075985", "CRT0066854\n(516 nM, aPKC Lead)"),
        "PRKCI-Lead-CHEMBL592030": ("PRKCI", -0.02, -0.32, "center", "#7F2704", "CHEMBL592030\n(1.49 μM)"),
        "Sotrastaurin": ("PRKCI", 0.02, 0.24, "center", "#B45309", "Sotrastaurin*\n(24.5 nM, cPKC Leak)"),
        "FRAX597": ("PAK1", 0.0, 0.24, "center", "#8B0000", "FRAX597 (12 nM)"),
        "PF-03758309": ("PAK1", 0.0, 0.22, "center", "#8B0000", "PF-03758309 (287 nM)"),
        "MRT67307": ("MARK2", 0.0, 0.24, "center", "#8B0000", "MRT67307 (87 nM)"),
        "Silmitasertib": ("CSNK2A1", 0.0, 0.24, "center", "#065F46", "Silmitasertib (13 nM)"),
        "H-89": ("PRKACB", 0.0, 0.24, "center", "#8B0000", "H-89 (176 nM)"),
    }
    for cname, (kg, dx, dy, ha, tcol, tstr) in lbl_specs.items():
        r_m = lg_df[(lg_df["compound_name"] == cname) & (lg_df["kinase_gene"] == kg)].iloc[0]
        xp = k_pos[kg] - 0.15
        ax_a.text(xp + dx, float(r_m["pIC50"]) + dy, tstr, ha=ha, va="center", fontsize=6.9, fontweight="bold", color=tcol)

    for xi in np.arange(0.5, 4.5, 1.0):
        ax_a.axvline(xi, color="#E2E8F0", lw=0.8, zorder=1)
    ax_a.axhline(6.0, color="#333333", linestyle="--", lw=1.0, label="1.0 μM Potency Cutoff (pIC50 = 6.0)")
    ax_a.scatter([], [], c="#D62728", marker="o", s=74, edgecolors="#222222", label="Verified Cognate Ser/Thr Inhibitors (n = 7)")
    ax_a.scatter([], [], c="#F59E0B", marker="^", s=74, edgecolors="#222222", label="*Sotrastaurin (AGC cPKC→aPKC Paralog Leakage)")
    ax_a.scatter([], [], c="#7F7F7F", marker="X", s=66, edgecolors="#222222", label="Gefitinib (EGFR) & Celecoxib (COX-2) Decoys (n = 10)")

    auc7 = rev_sum["section_b_biostatistics_and_95ci"]["boltz2_auroc_95ci"]["strict7_true_cognates_vs_10decoys_pIC50_auroc_95ci"]
    ax_a.text(
        0.98, 0.96,
        f"Cross-Class Decoy Separation:\nAUROC = {auc7[0]:.3f} (95% CI {auc7[1]:.3f}–{auc7[2]:.3f})\nMann–Whitney p = 5.15e−05",
        transform=ax_a.transAxes, va="top", ha="right", fontsize=7.3, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#F2FBF2", "edgecolor": "#2CA02C"},
    )
    ax_a.set_xticks(range(len(kinases)))
    ax_a.set_xticklabels(["PRKCI\n(3q26)", "PAK1\n(11q13 Axis)", "MARK2\n(11q13 Axis)", "CSNK2A1\n(CK2 Loop)", "PRKACB\n(PNI/Bone)"], fontweight="bold", fontsize=8.2)
    ax_a.set_xlim(-0.62, 4.55)
    ax_a.set_ylim(3.25, 8.95)
    ax_a.set_ylabel("Boltz-2 Predicted Potency pIC50 (−log10 M)")
    ax_a.set_title("a", loc="left", pad=6)
    ax_a.legend(loc="lower left", fontsize=6.9, frameon=True)
    ax_a.grid(True, axis="y", linestyle=":", alpha=0.45)

    # Panel b: PyMOL Ray-Traced 3D ATP-Pocket Cavities + RDKit 2D Depictions (top-right, 3 cols)
    ax_b = fig.add_subplot(gs[0, 3:])
    ax_b.imshow(np.asarray(pocket_img))
    ax_b.set_xticks([])
    ax_b.set_yticks([])
    for sp in ("top", "right", "left", "bottom"):
        ax_b.spines[sp].set_visible(False)
    ax_b.set_title("b", loc="left", pad=6)

    # Panel c: GAPDH-Baseline-Calibrated CellGemma E4B Net Reversal (showing KO: GAPDH = 0.00, KO: EGFR, PF-03758309, Sotrastaurin collapse!)
    ax_c = fig.add_subplot(gs[1, :2])
    featured_ids = [
        "DRUG_Silmitasertib",
        "DRUG_CRT0066854",
        "COMBO_CRT0066854_PLUS_FRAX597",
        "COMBO_FRAX597_PLUS_Silmitasertib",
        "DRUG_PF_03758309",
        "COMBO_CRT0066854_PLUS_H_89",
        "COMBO_CRT0066854_PLUS_Silmitasertib",
        "COMBO_CRT0066854_PLUS_MRT67307",
        "KO_01_PRKCI",
        "KO_10_GAPDH_NEGCTRL",
        "KO_09_EGFR_BENCHMARK",
        "KO_06_CSNK2A1",
        "DRUG_Gefitinib",
        "COMBO_Sotrastaurin_PLUS_PF_03758309",
        "DRUG_Celecoxib",
    ]
    cg_idx = cg_df.set_index("pert_id")
    sub_cg = cg_idx.loc[[pid for pid in featured_ids if pid in cg_idx.index]].copy()
    sub_cg = sub_cg.sort_values("gapdh_calibrated_net_reversal_score", ascending=True)
    cat_cols = {
        "Drug_Dual_Combination": "#D62728",
        "Drug_Single_Agent": "#0284C7",
        "CRISPR_Single_KO": "#7C3AED",
        "CRISPR_NegCtrl": "#111111",
        "CRISPR_Control": "#64748B",
        "Drug_Decoy_NegCtrl": "#94A3B8",
    }
    yp = np.arange(len(sub_cg))
    vals = sub_cg["gapdh_calibrated_net_reversal_score"].to_numpy()
    cols = ["#B45309" if idx == "COMBO_Sotrastaurin_PLUS_PF_03758309" else cat_cols.get(c, "#555555") for idx, c in zip(sub_cg.index, sub_cg["category"])]
    ax_c.barh(yp, vals, color=cols, edgecolor="#222222", height=0.64, lw=0.7)
    ax_c.axvline(0.0, color="#111111", lw=1.1, ls="--")

    def clean_pert_label(pid: str) -> str:
        s = (
            pid.replace("COMBO_", "Combo (0.5μM): ")
            .replace("_PLUS_", " + ")
            .replace("DRUG_", "Drug (1μM): ")
            .replace("PF_03758309", "PF-03758309")
            .replace("H_89", "H-89")
            .replace("KO_01_PRKCI", "CRISPR KO: PRKCI")
            .replace("KO_06_CSNK2A1", "CRISPR KO: CSNK2A1")
            .replace("KO_09_EGFR_BENCHMARK", "CRISPR KO: EGFR")
            .replace("KO_10_GAPDH_NEGCTRL", "KO: GAPDH (Baseline)")
        )
        return s

    ax_c.set_yticks(yp)
    ax_c.set_yticklabels([clean_pert_label(idx) for idx in sub_cg.index], fontsize=7.2, fontweight="bold")
    for yi, vi in zip(yp, vals):
        ha_v = "left" if vi >= 0 else "right"
        dx_v = 0.05 if vi >= 0 else -0.05
        v_clean = 0.0 if abs(vi) < 1e-6 else vi
        ax_c.text(v_clean + dx_v, yi, f"{v_clean:+.2f}", va="center", ha=ha_v, fontsize=7.0, fontweight="bold")
    ax_c.set_xlim(-1.85, 2.58)
    ax_c.set_xlabel("GAPDH-Calibrated CellGemma Net Reversal Score (Ext. ρ = 0.93)")
    ax_c.set_title("c", loc="left", pad=6)
    ax_c.grid(True, axis="x", linestyle=":", alpha=0.45)

    # Panel d: 6-Column Module Heatmap INCLUDING Cytotoxic Collapse Safety (-1.60) & Zero '-0.00' Bugs!
    ax_d = fig.add_subplot(gs[1, 2:4])
    heat_ids = [
        "COMBO_CRT0066854_PLUS_Silmitasertib",
        "COMBO_CRT0066854_PLUS_FRAX597",
        "COMBO_CRT0066854_PLUS_H_89",
        "DRUG_CRT0066854",
        "DRUG_Silmitasertib",
        "KO_10_GAPDH_NEGCTRL",
        "KO_06_CSNK2A1",
        "DRUG_Gefitinib",
        "COMBO_Sotrastaurin_PLUS_PF_03758309",
        "DRUG_Celecoxib",
    ]
    h_sub = cg_idx.loc[[pid for pid in heat_ids if pid in cg_idx.index]]
    m_cols = [
        "spliceosome_suppression_score",
        "invadopodia_mechano_suppression_score",
        "osteolytic_pemt_suppression_score",
        "homeostatic_oxphos_restoration_score",
        "compensatory_escape_penalty",
        "cytotoxic_collapse_penalty",
    ]
    mat = h_sub[m_cols].to_numpy(dtype=float)
    mat[:, 4] = -mat[:, 4]
    mat[:, 5] = -mat[:, 5]
    # Eliminate floating-point -0.00!
    mat[np.abs(mat) < 1e-6] = 0.0

    im = ax_d.imshow(mat, cmap="RdBu_r", aspect="auto", vmin=-1.8, vmax=2.4)
    ax_d.set_xticks(range(6))
    ax_d.set_xticklabels(["Splice\n(−SF3B1)", "Invad.\n(−PIEZO1)", "Osteo\n(−MMP14)", "OXPHOS\n(+COX5A)", "No Esc.\n(−MMP1)", "Safety\n(No Coll.)"], fontsize=6.9, fontweight="bold")
    ax_d.set_yticks(range(len(h_sub)))
    ax_d.set_yticklabels([
        r.replace("COMBO_", "").replace("_PLUS_", "+").replace("DRUG_", "").replace("PF_03758309", "PF-03758309").replace("H_89", "H-89")
         .replace("KO_10_GAPDH_NEGCTRL", "KO: GAPDH").replace("KO_06_CSNK2A1", "KO: CSNK2A1")
        for r in h_sub.index
    ], fontsize=7.0, fontweight="bold")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            txt_s = "0.00" if abs(v) < 0.005 else f"{v:+.2f}"
            ax_d.text(j, i, txt_s, ha="center", va="center", fontsize=6.7, fontweight="bold", color="white" if abs(v) > 1.35 else "#111111")
    plt.colorbar(im, ax=ax_d, fraction=0.042, pad=0.02)
    ax_d.set_title("d", loc="left", pad=6)

    # Panel e: Independent Wet-Lab Validation in Pure HPV-Negative OSCC Cell Lines (Broad DepMap 24Q2 CRISPR Chronos & GDSC2)
    ax_e = fig.add_subplot(gs[1, 4:])
    wet_genes = ["CSNK2A1", "YBX1", "PAK2", "CTTN", "SRSF1", "PRKCI", "PPFIA1", "MARK2", "EGFR", "PAK1"]
    dep_sub = dep_df[dep_df["gene_symbol"].isin(wet_genes)].sort_values("median_chronos_pure_oscc", ascending=False).reset_index(drop=True)
    ye = np.arange(len(dep_sub))
    med_ch = dep_sub["median_chronos_pure_oscc"].values
    err_lo = med_ch - dep_sub["iqr25_chronos"].values
    err_hi = dep_sub["iqr75_chronos"].values - med_ch
    cols_e = ["#64748B" if g == "EGFR" else ("#D62728" if v < -0.5 else "#0284C7") for g, v in zip(dep_sub["gene_symbol"], med_ch)]

    ax_e.barh(ye, med_ch, xerr=[np.maximum(0, err_lo), np.maximum(0, err_hi)], capsize=2.5, height=0.58, color=cols_e, alpha=0.88, edgecolor="#222222", lw=0.65)
    ax_e.axvline(0.0, color="#222222", lw=0.9)
    ax_e.axvline(-0.5, color="#B91C1C", lw=1.0, ls="--", label="Selective Essentiality (< −0.5)")

    # Add GDSC2 wet-lab IC50 summary callout box inside Panel e
    cx_rows = gdsc_df[gdsc_df["drug_name"].astype(str).str.contains("CX-4945|Silmitasertib", case=False, na=False)]
    gef_rows = gdsc_df[gdsc_df["drug_name"].astype(str).str.contains("^Gefitinib$", case=False, na=False)]
    gdsc_note = f"Pure HPV− Oral Cell Lines (n = {int(dep_sub['n_pure_oscc_cell_lines'].max())} CRISPR)\n"
    if not cx_rows.empty:
        r_cx = cx_rows.iloc[0]
        gdsc_note += f"GDSC2 CX-4945 (CK2): Med IC50 = {r_cx['median_IC50_uM']:.2f} μM (n={int(r_cx['n_pure_oscc_lines_tested'])})\n"
    if not gef_rows.empty:
        r_gf = gef_rows.iloc[0]
        amp_r = r_gf["spearman_LN_IC50_vs_3q26_11q13_amplicon"]
        amp_s = f", 3q26/11q13 ρ={amp_r:+.2f}" if pd.notna(amp_r) else ""
        gdsc_note += f"GDSC2 Gefitinib: Med IC50 = {r_gf['median_IC50_uM']:.2f} μM{amp_s}"

    ax_e.text(
        0.03, 0.05, gdsc_note.strip(), transform=ax_e.transAxes, fontsize=6.7, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FFFDF0", "edgecolor": "#D9A441"},
    )
    ax_e.set_yticks(ye)
    ax_e.set_yticklabels(dep_sub["gene_symbol"].values, fontweight="bold", fontsize=8.1)
    ax_e.set_xlabel("Broad DepMap 24Q2 Wet-Lab CRISPR Chronos Effect (Median ± IQR)")
    ax_e.set_title("e", loc="left", pad=6)
    ax_e.legend(loc="upper left", fontsize=6.9, frameon=True)
    ax_e.grid(True, axis="x", linestyle=":", alpha=0.45)

    return save_fig_and_sync(fig, "Figure7_Stage4_CellGemma_DualDrug_and_Boltz2_Pocket_Selectivity.png")


# ==============================================================================
# VIDEO S3 v2 UPDATE: Promote Selective PRKCI Lead CRT0066854 (Preserving All v1 Videos!)
# ==============================================================================
def update_video_s3_v2_with_crt0066854(n_frames: int = 120) -> None:
    import sys
    sys.path.insert(0, str(ROOT / "scripts" / "stage4"))
    import importlib
    v2_mod = importlib.import_module("08_render_cinema_v2_supplementary_videos")

    t_start = time.time()
    poses_dir = S4_DIR / "colab04_boltz2_ligand_return" / "poses"
    lg_df = pd.read_csv(REV_DIR / "02_boltz2_ligand_selectivity_paralog_audited.csv")
    cur_df = pd.read_csv(S4_DIR / "05_stage4_curated_kinase_inhibitors_and_decoys.csv").set_index("compound_name")
    cg_df = pd.read_csv(REV_DIR / "02_cellgemma_gapdh_calibrated_and_external_signatures.csv").set_index("pert_id")

    rd_silm = render_rdkit_badge(str(cur_df.loc["Silmitasertib", "canonical_smiles"]), width=224, height=118)
    rd_crt = render_rdkit_badge(str(cur_df.loc["CRT0066854", "canonical_smiles"]), width=224, height=118)

    ck2_frames: dict[int, Image.Image] = {}
    v_ck2 = setup_pocket_scene(
        poses_dir / "L_CSNK2A1_Silmitasertib_ACTIVE_model_0.cif",
        "ck2", [0.05, 0.68, 0.46], PSE_DIR / "VideoS3_CSNK2A1_Silmitasertib.pse",
    )
    tmp_p = WORK_DIR / "tmp_s3_rev_pocket.png"
    for fi in range(n_frames):
        phase = 2.0 * np.pi * (fi / n_frames)
        cmd.set_view(v_ck2)
        cmd.turn("y", 30.0 * np.sin(phase))
        cmd.turn("x", 9.0 * np.cos(phase))
        cmd.ray(534, 520)
        cmd.png(str(tmp_p))
        ck2_frames[fi] = Image.open(tmp_p).convert("RGB").copy()

    crt_frames: dict[int, Image.Image] = {}
    v_crt = setup_pocket_scene(
        poses_dir / "L_PRKCI_CRT0066854_ACTIVE_model_0.cif",
        "prkci_crt", [0.02, 0.52, 0.78], PSE_DIR / "VideoS3_PRKCI_CRT0066854.pse",
    )
    for fi in range(n_frames):
        phase = 2.0 * np.pi * (fi / n_frames)
        cmd.set_view(v_crt)
        cmd.turn("y", 30.0 * np.sin(phase))
        cmd.turn("x", 9.0 * np.cos(phase))
        cmd.ray(534, 520)
        cmd.png(str(tmp_p))
        crt_frames[fi] = Image.open(tmp_p).convert("RGB").copy()

    kinases = ["PRKCI", "PAK1", "MARK2", "CSNK2A1", "PRKACB"]
    k_map = {k: i for i, k in enumerate(kinases)}
    frames_out: list[np.ndarray] = []

    for fi in range(n_frames):
        prog = fi / max(1, n_frames - 1)
        reveal = min(1.0, fi / max(1.0, n_frames * 0.68))
        chapter = (
            "All-Atom ATP-Cleft Cavity Docking & GAPDH-Calibrated Perturbation  —  "
            + (
                "Subfamily-Selective PRKCI (CRT0066854) & CK2 (Silmitasertib) Binding vs. Decoy Rejection"
                if prog < 0.50
                else "Deconvolving cPKC Paralog Leakage & Resolving Gefitinib Escape via Dual Blockade"
            )
        )
        canvas = v2_mod.create_base_canvas(
            "All-Atom Pocket Selectivity, Paralog-Leakage Deconvolution & Dual-Kinase Reversal of EGFR Escape",
            "Genome Medicine | Additional file 4: Video S3",
            chapter, prog, accent_rgb=(2, 132, 199),
        )

        # Card 1: CSNK2A1 + Silmitasertib
        v2_mod.draw_studio_card(canvas, (28, 144, 594, 1050), "CSNK2A1 (CK2α) + Silmitasertib", "FDA Orphan oral inhibitor (CX-4945) — blocks YBX1:pS174 splicing hub", top_stripe=(5, 150, 105))
        v2_mod.draw_kpi_pill(canvas, 44, 210, 534, ["Pred. IC50 = 13.4 nM   |   Binder Prob = 0.922   |   ligand_ipTM = 0.990", "274.6× Selective over Matched Decoy (Celecoxib: 3.69 μM)"], bg_rgb=(236, 253, 245), border_rgb=(52, 211, 153))
        canvas.paste(ck2_frames[fi], (44, 272))
        draw = ImageDraw.Draw(canvas)
        draw.rounded_rectangle([44, 804, 578, 1036], radius=12, fill=v2_mod.WELL_BG, outline=(203, 213, 225), width=1)
        draw.rounded_rectangle([56, 816, 288, 942], radius=8, fill=(255, 255, 255), outline=(226, 232, 240), width=1)
        canvas.paste(rd_silm, (60, 820))
        draw.text((302, 820), "Silmitasertib (CX-4945)", fill=v2_mod.TEXT_NAVY, font=v2_mod.FONT_KPI)
        draw.text((302, 844), "ChEMBL1230165  |  Phase II Oral", fill=v2_mod.TEXT_SLATE, font=v2_mod.FONT_SMALL)
        draw.text((302, 866), "MW: 349.8 Da  |  TPSA: 75.1 Å²", fill=v2_mod.TEXT_SLATE, font=v2_mod.FONT_SMALL)
        draw.text((302, 888), "PAINS: 0 alerts | GDSC2 Active", fill=v2_mod.TEXT_SLATE, font=v2_mod.FONT_SMALL)
        draw.text((302, 914), "Hinge H-bonds: <= 3.6 Å (Orange)", fill=(180, 83, 9), font=v2_mod.FONT_SMALL)
        v2_mod.draw_legend_footer(canvas, (56, 952, 566, 1026), [((13, 173, 117), "Silmitasertib (13.4 nM)", "circle"), ((217, 179, 115), "ATP-Cleft Sidechains", "box"), ((51, 92, 158), "CK2α N/C-Lobe Ribbon", "box"), ((234, 88, 12), "Polar Hinge Contacts", "dash")])

        # Card 2: 3q26 PRKCI + Selective Atypical PKC Lead CRT0066854!
        v2_mod.draw_studio_card(canvas, (612, 144, 1178, 1050), "3q26 PRKCI (PKCι) + CRT0066854", "Crystal-validated selective aPKC lead (Kjær 2013) — avoids cPKC toxicity", top_stripe=(2, 132, 199))
        v2_mod.draw_kpi_pill(canvas, 628, 210, 534, ["Boltz-2 IC50 = 516 nM (Exp. 132 nM)  |  ligand_ipTM = 0.968  |  pLDDT = 80.1", "28.8× over Gefitinib Decoy (14.87 μM)  |  Eliminates cPKC Collapse"], bg_rgb=(240, 249, 255), border_rgb=(56, 189, 248))
        canvas.paste(crt_frames[fi], (628, 272))
        draw.rounded_rectangle([628, 804, 1162, 1036], radius=12, fill=v2_mod.WELL_BG, outline=(203, 213, 225), width=1)
        draw.rounded_rectangle([640, 816, 872, 942], radius=8, fill=(255, 255, 255), outline=(226, 232, 240), width=1)
        canvas.paste(rd_crt, (644, 820))
        draw.text((886, 820), "CRT0066854 (Selective aPKC)", fill=v2_mod.TEXT_NAVY, font=v2_mod.FONT_KPI)
        draw.text((886, 844), "ChEMBL3732675  |  Thienopyrimidine", fill=v2_mod.TEXT_SLATE, font=v2_mod.FONT_SMALL)
        draw.text((886, 866), "Selective PKCι/ζ (Exp. IC50 132 nM)", fill=v2_mod.TEXT_SLATE, font=v2_mod.FONT_SMALL)
        draw.text((886, 888), "PAINS: 0 alerts | Zero Collapse", fill=v2_mod.TEXT_SLATE, font=v2_mod.FONT_SMALL)
        draw.text((886, 914), "Note: Sotrastaurin = cPKC Paralog Leak", fill=(180, 83, 9), font=v2_mod.FONT_SMALL)
        v2_mod.draw_legend_footer(canvas, (640, 952, 1150, 1026), [((5, 133, 199), "CRT0066854 (516 nM)", "circle"), ((217, 179, 115), "PRKCI Pocket Sidechains", "box"), ((51, 92, 158), "PRKCI Kinase Domain", "box"), ((234, 88, 12), "Polar Hinge Contacts", "dash")])

        # Right Top: Boltz-2 Benchmark with Paralog-Leakage Flag
        v2_mod.draw_studio_card(canvas, (1196, 144, 1892, 586), "Boltz-2 Pocket Benchmark & Paralog-Leakage Audit (AUROC = 1.000)", "7 verified cognate Ser/Thr inhibitors + 1 cPKC paralog leak vs. 10 decoys", top_stripe=(2, 132, 199))
        fig_af, ax_af = plt.subplots(figsize=(6.65, 3.55), dpi=100, facecolor="white")
        ax_af.set_facecolor("#FFFFFF")
        ax_af.axhspan(6.0, 8.75, color="#ECFDF5", alpha=0.85)
        ax_af.axhspan(3.30, 6.0, color="#FFF1F2", alpha=0.75)
        ax_af.axhline(6.0, color="#D97706", linestyle="--", lw=1.2)
        n_show = max(3, int(round(reveal * len(lg_df))))
        for _, r in lg_df.iloc[:n_show].iterrows():
            is_act = r["pair_category"] == "Cognate_Active_Inhibitor"
            is_leak = r["compound_name"] == "Sotrastaurin"
            xp = k_map[r["kinase_gene"]] + (-0.14 if is_act else 0.14)
            ax_af.scatter(xp, r["pIC50"], c="#F59E0B" if is_leak else ("#059669" if is_act else "#E11D48"), marker="^" if is_leak else ("o" if is_act else "X"), s=92 if is_act else 82, edgecolors="white", linewidths=0.9, zorder=5)
            if is_act and r["compound_name"] in ("Silmitasertib", "CRT0066854", "FRAX597", "MRT67307", "H-89"):
                ax_af.text(xp, float(r["pIC50"]) + 0.18, f"{r['compound_name']}\n({r['pred_IC50_nM']:.0f} nM)", fontsize=7.1, color="#065F46", ha="center", fontweight="bold")
        ax_af.scatter([], [], c="#059669", marker="o", s=76, label="Cognate Active Ser/Thr Inhibitors (AUROC = 1.000)")
        ax_af.scatter([], [], c="#F59E0B", marker="^", s=76, label="Sotrastaurin (cPKC Paralog Leak; Rejected by CellGemma)")
        ax_af.scatter([], [], c="#E11D48", marker="X", s=76, label="Gefitinib / Celecoxib Decoys (Median 20.7 μM)")
        ax_af.set_xticks(range(5))
        ax_af.set_xticklabels(kinases, fontsize=9.2, fontweight="bold", color="#0F172A")
        ax_af.set_xlim(-0.65, 4.65); ax_af.set_ylim(3.30, 8.85)
        ax_af.set_ylabel("Predicted Potency (pIC50)", fontsize=9.4, fontweight="bold")
        ax_af.grid(True, color="#E2E8F0", lw=0.7); ax_af.spines["top"].set_visible(False); ax_af.spines["right"].set_visible(False)
        ax_af.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=7.6)
        fig_af.tight_layout(pad=0.7)
        canvas.paste(v2_mod.fig_to_pil(fig_af), (1210, 212))
        plt.close(fig_af)

        # Right Bottom: GAPDH-Calibrated CellGemma Bar Chart
        v2_mod.draw_studio_card(canvas, (1196, 604, 1892, 1050), "GAPDH-Calibrated CellGemma: Pathway Complementarity vs. Escape", "Baseline KO: GAPDH = 0.00 | Deconvolving +MMP1/+ENG escape & pan-PKC collapse", top_stripe=(124, 58, 237))
        fig_cg, ax_cg = plt.subplots(figsize=(6.65, 3.60), dpi=100, facecolor="white")
        ax_cg.set_facecolor("#FFFFFF")
        bar_specs = [
            ("COMBO_CRT0066854_PLUS_FRAX597", "0.5μM Dual:\nCRT + FRAX597", "#059669", "−FSTL3/−TRAF6 | +OXPHOS"),
            ("COMBO_CRT0066854_PLUS_Silmitasertib", "0.5μM Dual:\nCRT + Silmitasertib", "#0284C7", "−SF3B1/−PIEZO1 | 0% MMP1"),
            ("KO_10_GAPDH_NEGCTRL", "Neg. Control:\nCRISPR KO GAPDH", "#334155", "0.00 Calibration Baseline"),
            ("DRUG_Gefitinib", "EGFR TKI (1μM):\nGefitinib", "#E11D48", "+ENG/+HEY2/+STMN2 Escape"),
            ("COMBO_Sotrastaurin_PLUS_PF_03758309", "cPKC Leak Combo:\nSotrastaurin+PF", "#B45309", "−71/+0 Cytotoxic Collapse!"),
        ]
        yp = np.arange(len(bar_specs))
        vals = [float(cg_df.loc[pid, "gapdh_calibrated_net_reversal_score"]) * reveal for pid, _, _, _ in bar_specs]
        ax_cg.axvspan(0, 2.45, color="#F0FDF4", alpha=0.65)
        ax_cg.axvspan(-1.45, 0, color="#FFF1F2", alpha=0.65)
        ax_cg.barh(yp, vals, color=[c for _, _, c, _ in bar_specs], height=0.56, edgecolor="#0F172A", linewidth=0.6, zorder=4)
        ax_cg.axvline(0.0, color="#0F172A", lw=1.1, zorder=5)
        if reveal > 0.72:
            for i, (v, (_, _, _, note)) in enumerate(zip(vals, bar_specs)):
                v_disp = 0.0 if abs(v) < 1e-5 else v
                if v_disp >= 0:
                    ax_cg.text(v_disp + 0.04, i, f"{v_disp:+.2f} ({note})", va="center", ha="left", fontsize=7.3, color="#0F172A", fontweight="bold")
                else:
                    ax_cg.text(0.04, i, f"{v_disp:+.2f} ({note})", va="center", ha="left", fontsize=7.3, color="#9F1239", fontweight="bold")
        ax_cg.invert_yaxis()
        ax_cg.set_yticks(yp)
        ax_cg.set_yticklabels([lb for _, lb, _, _ in bar_specs], fontsize=8.1, fontweight="bold", color="#0F172A")
        ax_cg.set_xlim(-1.35, 2.50)
        ax_cg.set_xlabel("GAPDH-Calibrated Net Multi-Axis Reversal Score", fontsize=9.0, fontweight="bold")
        ax_cg.grid(True, axis="x", color="#E2E8F0", lw=0.7); ax_cg.spines["top"].set_visible(False); ax_cg.spines["right"].set_visible(False)
        fig_cg.tight_layout(pad=0.7)
        canvas.paste(v2_mod.fig_to_pil(fig_cg), (1210, 672))
        plt.close(fig_cg)
        frames_out.append(np.asarray(canvas))

    v2_mod.save_mp4_and_gif(
        frames_out,
        VID_DIR / "Supplementary_Video_S3_v2_PyMOL3D_Pocket_Selectivity_and_EGFR_Escape.mp4",
        VID_DIR / "Supplementary_Video_S3_v2_Demo.gif",
    )
    print(f"[UPDATED VIDEO S3 v2] CRT0066854-aligned HD video rendered in {time.time() - t_start:.1f}s (all v1 videos untouched).")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["all", "figs", "s3"], default="all")
    args = parser.parse_args()
    try:
        if args.only in ("all", "figs"):
            render_figure1()
            render_figure2()
            render_figure3()
            render_figure4()
            render_figure5()
            render_figure6()
            render_figure7()
        if args.only in ("all", "s3"):
            update_video_s3_v2_with_crt0066854()
    finally:
        cmd.quit()


if __name__ == "__main__":
    main()
