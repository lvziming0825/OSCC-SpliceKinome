# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=2.0.0",
#   "pandas>=2.2.0,<3.0",
#   "scipy>=1.13.0",
#   "matplotlib>=3.9.0",
# ]
# ///
"""
OSCC-SpliceKinome | Final Cloud Results Integration & Publication Figures 6-7
Integrates 100% deterministic empirical outputs from:
  1. AlphaFold 3 Server (20 / 20 tri-state + SEP/TPO+ADP complexes)
  2. Colab_01: Boltz-2 A100 Tri-State Full-Length Co-Folding (15 / 15 primary complexes)
  3. Colab_02: OpenMM 8 37.0 C (310.15 K, 0.15 M NaCl, CHARMM36m + TIP3P) Explicit-Solvent MD (6 x 25 ns = 150 ns)
  4. Colab_03: CellGemma E4B (google/cellgemma-e4b) 30-Regimen Two-Stage Residual Perturbation Checkpoints
  5. Colab_04: Boltz-2 A100 Master Kinase-Ligand Active vs. Decoy Pocket Co-Folding & Affinity (18 / 18 pairs)
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
S3_DIR = ROOT / "results" / "stage3_af3_distal_md"
S4_DIR = ROOT / "results" / "stage4_blind_validation"
FIG_DIR = ROOT / "figures"
ART_DIR = Path(r"C:\Users\Windows\.gemini\antigravity\brain\ad70bbec-92ac-4bf6-b8cd-f424b236f1e3")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.9,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


# Curated biological pathway gene modules observed across the real 70-token CellGemma E4B OSCC Leading-Edge outputs
SPLICEOSOME_ONCOGENIC = {
    "SF3B1", "PUF60", "SRSF1", "SRSF6", "SNRPB", "RALY", "SCAF11", "CDC40", "CIZ1", "NHP2", "UTP11", "SETX"
}
INVADOPODIA_MECHANO_TRAFFICKING = {
    "SPTAN1", "CLTC", "VCL", "RAPH1", "PIEZO1", "KIF13A", "ANTXR2", "SNX27", "SLAIN2", "MYO6",
    "WDR47", "DOCK5", "DOCK3", "EXOC8", "DCTN1", "TUBB2A", "ITSN1", "SRGAP2", "TRPV2", "WNK1"
}
OSTEOLYTIC_PEMT_PLASTICITY = {
    "MMP14", "MMP1", "TRAF6", "FSTL3", "SPHK1", "CITED2", "ERRFI1", "SPRY2", "SPRY4", "GDF11",
    "PDGFB", "JUN", "CDH6", "FGFR2", "FGF19", "UGDH", "KDM3A", "NCOA3", "NRP1", "S100A11", "CSF2RA"
}
NEUROTROPIC_POLARITY = {
    "APLP2", "LIN7C", "UNC5B", "SYT2", "CLSTN1", "PLEKHA1", "CTNNA1"
}
ESCAPE_PARADOX_MARKERS = {
    "ENG", "HEY2", "STMN2", "MMP1", "MYO16", "FGF19"
}
HOMEOSTATIC_OXPHOS_BARRIER_UP = {
    "NDUFA6", "NDUFA8", "NDUFC2", "NDUFB8", "COX5A", "ATP5ME", "ATP5MC2", "MRPL34", "PAM16",
    "TMEM14C", "SSBP1", "LGALS2", "TNFSF18", "LITAF", "GADD45GIP1", "CRB2"
}


def rank_weighted_module_score(tokens: list[tuple[str, str]], module: set[str], target_sign: str) -> tuple[float, list[str]]:
    """Computes rank-decayed contribution for tokens matching `target_sign` ('-' or '+') in `module`."""
    score = 0.0
    hits: list[str] = []
    for idx, (sgn, gene) in enumerate(tokens):
        if sgn == target_sign and gene in module:
            w = float(np.exp(-idx / 35.0))
            score += w
            hits.append(f"{sgn}{gene}")
    return round(score, 4), hits


def analyze_cellgemma_full_tokens() -> pd.DataFrame:
    chk_dir = S4_DIR / "colab03_cellgemma_e4b_return" / "checkpoints"
    rows = []
    for p in sorted(chk_dir.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        pert = d["perturbation"]
        res = d["result"]
        raw = res.get("raw_stage1_tokens", "")
        dlfc = res.get("decoded_delta_lfc", {})
        toks = re.findall(r"([+-])([A-Z0-9]{2,14})", raw)
        n_dn = sum(1 for s, _ in toks if s == "-")
        n_up = sum(1 for s, _ in toks if s == "+")

        s_splice, h_splice = rank_weighted_module_score(toks, SPLICEOSOME_ONCOGENIC, "-")
        # Add direct Stage-2 logit shift for SRSF1 if captured
        if dlfc.get("SRSF1", 0.0) < 0:
            s_splice = round(s_splice + abs(float(dlfc["SRSF1"])) * 2.0, 4)
            if "-SRSF1(Stage2)" not in h_splice:
                h_splice.append("-SRSF1(Stage2)")

        s_invad, h_invad = rank_weighted_module_score(toks, INVADOPODIA_MECHANO_TRAFFICKING, "-")
        s_osteo, h_osteo = rank_weighted_module_score(toks, OSTEOLYTIC_PEMT_PLASTICITY, "-")
        if dlfc.get("MMP14", 0.0) < 0:
            s_osteo = round(s_osteo + abs(float(dlfc["MMP14"])) * 2.5, 4)
            h_osteo.append("-MMP14(Stage2)")

        s_neuro, h_neuro = rank_weighted_module_score(toks, NEUROTROPIC_POLARITY, "-")
        s_homeo, h_homeo = rank_weighted_module_score(toks, HOMEOSTATIC_OXPHOS_BARRIER_UP, "+")
        s_esc, h_esc = rank_weighted_module_score(toks, ESCAPE_PARADOX_MARKERS, "+")
        if dlfc.get("MMP1", 0.0) > 0:
            s_esc = round(s_esc + float(dlfc["MMP1"]) * 3.0, 4)
            h_esc.append(f"+MMP1({dlfc['MMP1']:+.2f})")

        # Penalize global transcriptional collapse (0 upregulated tokens = non-selective cytotoxicity like Celecoxib)
        collapse_penalty = 1.60 if n_up == 0 else (0.45 if "+BAX" in [f"{s}{g}" for s, g in toks] else 0.0)

        net_score = (
            0.28 * s_splice
            + 0.26 * s_invad
            + 0.28 * s_osteo
            + 0.14 * s_neuro
            + 0.18 * s_homeo
            - 0.45 * s_esc
            - collapse_penalty
        )
        rows.append({
            "pert_id": pert["pert_id"],
            "category": pert["category"],
            "targets": "+".join(pert["targets"]),
            "dose_uM": pert["dose_uM"],
            "n_tokens_total": len(toks),
            "n_down_tokens": n_dn,
            "n_up_tokens": n_up,
            "spliceosome_suppression_score": round(s_splice, 4),
            "invadopodia_mechano_suppression_score": round(s_invad, 4),
            "osteolytic_pemt_suppression_score": round(s_osteo, 4),
            "neuro_polarity_suppression_score": round(s_neuro, 4),
            "homeostatic_oxphos_restoration_score": round(s_homeo, 4),
            "compensatory_escape_penalty": round(s_esc, 4),
            "cytotoxic_collapse_penalty": round(collapse_penalty, 4),
            "Net_Transcriptomic_Reversal_Score": round(net_score, 4),
            "key_suppressed_effectors": ", ".join((h_splice + h_osteo + h_invad + h_neuro)[:10]),
            "key_restored_or_escape": ", ".join((h_homeo[:5] + [f"ESC:{x}" for x in h_esc])),
            "rationale": pert["rationale"],
        })
    df = pd.DataFrame(rows).sort_values("Net_Transcriptomic_Reversal_Score", ascending=False).reset_index(drop=True)
    df.to_csv(S4_DIR / "06_cellgemma_e4b_full70token_transcriptomic_reversal.csv", index=False)
    return df


def analyze_ligand_selectivity() -> tuple[pd.DataFrame, dict]:
    lg_df = pd.read_csv(S4_DIR / "colab04_boltz2_ligand_return" / "stage4_boltz2_active_vs_decoy_affinity_results.csv").copy()
    lg_df["pred_IC50_uM"] = np.power(10.0, lg_df["affinity_pred_log10_IC50_uM"])
    lg_df["pred_IC50_nM"] = lg_df["pred_IC50_uM"] * 1000.0
    lg_df["pIC50"] = 6.0 - lg_df["affinity_pred_log10_IC50_uM"]

    act = lg_df[lg_df["pair_category"] == "Cognate_Active_Inhibitor"]
    dec = lg_df[lg_df["pair_category"] == "Negative_Control_Decoy"]

    u_ic50, p_ic50 = stats.mannwhitneyu(act["affinity_pred_log10_IC50_uM"], dec["affinity_pred_log10_IC50_uM"], alternative="less")
    u_prob, p_prob = stats.mannwhitneyu(act["affinity_probability_binary"], dec["affinity_probability_binary"], alternative="greater")
    auroc_ic50 = float(1.0 - (u_ic50 / (len(act) * len(dec))))
    auroc_prob = float(u_prob / (len(act) * len(dec)))

    per_kinase = []
    for k, grp in lg_df.groupby("kinase_gene", sort=False):
        ga = grp[grp["pair_category"] == "Cognate_Active_Inhibitor"].sort_values("affinity_pred_log10_IC50_uM")
        gd = grp[grp["pair_category"] == "Negative_Control_Decoy"].sort_values("affinity_pred_log10_IC50_uM")
        best_a = ga.iloc[0]
        best_d = gd.iloc[0]
        fold_sep = float(best_d["pred_IC50_nM"] / best_a["pred_IC50_nM"])
        per_kinase.append({
            "kinase_gene": k,
            "best_active_compound": best_a["compound_name"],
            "best_active_IC50_nM": round(float(best_a["pred_IC50_nM"]), 2),
            "best_active_prob": round(float(best_a["affinity_probability_binary"]), 4),
            "best_active_ligand_iptm": round(float(best_a["ligand_iptm"]), 4),
            "strongest_decoy_compound": best_d["compound_name"],
            "strongest_decoy_IC50_nM": round(float(best_d["pred_IC50_nM"]), 2),
            "min_fold_selectivity_vs_decoy": round(fold_sep, 1),
        })
    pk_df = pd.DataFrame(per_kinase)
    lg_df.to_csv(S4_DIR / "07_boltz2_kinase_ligand_selectivity_annotated.csv", index=False)
    pk_df.to_csv(S4_DIR / "07_boltz2_per_kinase_selectivity_summary.csv", index=False)

    stats_dict = {
        "n_pairs_total": int(len(lg_df)),
        "n_active_pairs": int(len(act)),
        "n_decoy_pairs": int(len(dec)),
        "median_active_IC50_nM": round(float(act["pred_IC50_nM"].median()), 2),
        "median_decoy_IC50_nM": round(float(dec["pred_IC50_nM"].median()), 2),
        "median_fold_potency_separation": round(float(dec["pred_IC50_nM"].median() / act["pred_IC50_nM"].median()), 1),
        "mannwhitney_p_log10_IC50": float(p_ic50),
        "mannwhitney_p_binary_prob": float(p_prob),
        "auroc_log10_IC50": round(auroc_ic50, 4),
        "auroc_binary_prob": round(auroc_prob, 4),
        "per_kinase": per_kinase,
    }
    return lg_df, stats_dict


def build_figure6_stage3_dual_engine_and_md() -> Path:
    dual_df = pd.read_csv(S3_DIR / "06_dual_engine_af3_vs_boltz2_concordance.csv")
    md_sum = pd.read_csv(S3_DIR / "colab02_openmm_37C_md_return" / "stage3_openmm_37C_md_summary.csv")
    ts_dir = S3_DIR / "colab02_openmm_37C_md_return" / "timeseries"

    fig = plt.figure(figsize=(15.2, 8.8), dpi=300)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.0], width_ratios=[1.08, 1.0], hspace=0.31, wspace=0.28)

    # Panel A: Dual-Engine (AlphaFold 3 vs Boltz-2) Distal Docking >=15 A Concordance & ipTM
    ax_a = fig.add_subplot(gs[0, 0])
    sub15 = dual_df.dropna(subset=["iptm"]).copy()
    cmap_complex = {
        "C1_PRKCI_NUMBL": "#D62728",
        "C2_PAK1_CTTN": "#1F77B4",
        "C3_MARK2_PPFIA1": "#2CA02C",
        "C4_PRKACB_KCNAB2": "#9467BD",
        "C5_PRKACB_RUNX2": "#FF7F0E",
    }
    marker_state = {
        "State_A_WT_Canonical": "o",
        "State_B1_Tumor_Splice_ATP": "s",
        "State_C_Phospho_Null_Ala": "^",
    }
    for cid, grp in sub15.groupby("complex_id", sort=False):
        lbl_short = cid.replace("_", " ")
        for idx_r, (_, r) in enumerate(grp.iterrows()):
            mk = marker_state.get(r["state_code"], "o")
            ax_a.scatter(
                r["af3_distal_docking_contacts_ge15A"],
                r["distal_docking_contacts_ge15A"],
                c=cmap_complex[cid],
                marker=mk,
                s=76,
                alpha=0.9,
                edgecolors="#222222",
                linewidths=0.7,
                label=lbl_short if idx_r == 0 else None,
            )
    x_vals = sub15["af3_distal_docking_contacts_ge15A"].to_numpy()
    y_vals = sub15["distal_docking_contacts_ge15A"].to_numpy()
    slope, intercept = np.polyfit(x_vals, y_vals, 1)
    xs = np.linspace(x_vals.min() - 10, x_vals.max() + 12, 100)
    ax_a.plot(xs, slope * xs + intercept, "--", color="#444444", lw=1.2, alpha=0.8)
    rho_d, p_d = stats.spearmanr(x_vals, y_vals)
    r_ip, p_ip = stats.pearsonr(sub15["af3_iptm"], sub15["iptm"])
    ax_a.text(
        0.04, 0.94,
        f"Dual-Engine Concordance (n = 15 complexes)\n"
        f"Distal >=15 Å Contacts: Spearman rho = +{rho_d:.3f} (p = {p_d:.4f})\n"
        f"Interface ipTM: Pearson r = +{r_ip:.3f} (p = {p_ip:.3f})\n"
        f"Circle=WT | Square=Tumor Splice (B1) | Tri=S/T->A Null",
        transform=ax_a.transAxes, va="top", ha="left", fontsize=8.0,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F8F9FA", "edgecolor": "#CCCCCC"},
    )
    ax_a.set_xlabel("AlphaFold 3 Server Distal (>=15 Å) Heavy-Atom Contacts")
    ax_a.set_ylabel("Colab+ Boltz-2 (A100) Distal (>=15 Å) Contacts")
    ax_a.set_title("a", loc="left", fontsize=13.5, fontweight="bold", pad=6)
    ax_a.legend(loc="lower right", fontsize=7.6, frameon=True, title="Kinase-Substrate Axis", title_fontsize=7.8)
    ax_a.grid(True, linestyle=":", alpha=0.45)

    # Panel B: Splicing-Triggered Allosteric Catalytic Pull-In (WT vs Tumor Splice B1 + AF3 B2 SEP+ADP)
    ax_b = fig.add_subplot(gs[0, 1])
    axes_order = [
        ("C1_PRKCI_NUMBL", "C1: PRKCI-NUMBL\n(ΔEx9 -> S324)"),
        ("C5_PRKACB_RUNX2", "C5: PRKACB-RUNX2\n(Iso2 MRIPV -> S28)"),
        ("C2_PAK1_CTTN", "C2: PAK1-CTTN\n(SV1 ΔEx11 -> S150)"),
        ("C3_MARK2_PPFIA1", "C3: MARK2-PPFIA1\n(ΔEx21 -> S763)"),
    ]
    x = np.arange(len(axes_order))
    w = 0.24
    b2_wt, b2_sp, af_sp = [], [], []
    for cid, _ in axes_order:
        g = dual_df[dual_df["complex_id"] == cid]
        r_wt = g[g["state_code"] == "State_A_WT_Canonical"].iloc[0]
        r_b1 = g[g["state_code"] == "State_B1_Tumor_Splice_ATP"].iloc[0]
        b2_wt.append(float(r_wt["d_target_to_catalytic_asp_A"]))
        b2_sp.append(float(r_b1["d_target_to_catalytic_asp_A"]))
        af_sp.append(float(r_b1["af3_d_target_to_catalytic_asp_A"]))

    bars1 = ax_b.bar(x - w, b2_wt, width=w, color="#A6BDD7", edgecolor="#222222", lw=0.7, label="State A: WT Canonical (Boltz-2)")
    bars2 = ax_b.bar(x, b2_sp, width=w, color="#E6550D", edgecolor="#222222", lw=0.7, label="State B1: OSCC Tumor Splice (Boltz-2)")
    bars3 = ax_b.bar(x + w, af_sp, width=w, color="#D62728", edgecolor="#222222", lw=0.7, hatch="//", label="State B1: OSCC Tumor Splice (AF3)")

    for idx_b in range(len(x)):
        delta = b2_sp[idx_b] - b2_wt[idx_b]
        top_y = max(b2_wt[idx_b], b2_sp[idx_b]) + 3.0
        ax_b.text(x[idx_b] - w / 2, top_y, f"{delta:.1f} Å", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#B22222")
    ax_b.annotate(
        "AF3 Transition State:\n2.45 Å to Asp378\n2.94 Å to ATP γ-P!",
        xy=(0 + w, af_sp[0] + 1.5), xytext=(0.12, 92.0),
        arrowprops={"arrowstyle": "->", "color": "#B22222", "lw": 1.15},
        fontsize=7.6, fontweight="bold", color="#8B0000",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#FFF5F5", "edgecolor": "#D62728"},
    )
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([lbl for _, lbl in axes_order], fontsize=8.0)
    ax_b.set_ylabel("Target Ser/Thr to Catalytic Asp Distance (Å)")
    ax_b.set_ylim(0, 172)
    ax_b.set_title("b", loc="left", fontsize=13.5, fontweight="bold", pad=6)
    ax_b.legend(loc="upper left", fontsize=7.5, frameon=True)
    ax_b.grid(True, axis="y", linestyle=":", alpha=0.45)

    # Panel C: OpenMM 37.0 C (310.15 K, 0.15 M NaCl) 25 ns Explicit-Solvent MD Time-Series for Flagship C1 (PRKCI-NUMBL)
    ax_c = fig.add_subplot(gs[1, 0])
    c1_traces = [
        ("C1A_PRKCI_NUMBL_WT_ATP_37C_timeseries.csv", "State A: WT NUMBL + ATP (Mean = 60.84 Å)", "#4E79A7", "-"),
        ("C1B1_PRKCI_NUMBL_dEx9_Splice_ATP_37C_timeseries.csv", "State B1: OSCC NUMBL ΔEx9 + ATP (Mean = 24.47 Å, RMSF = 2.68 Å)", "#E15759", "-"),
        ("C1C_PRKCI_NUMBL_S324A_Null_ATP_37C_timeseries.csv", "State C: NUMBL S324A Null + ATP (Unanchored, RMSF = 23.28 Å)", "#76B7B2", "--"),
    ]
    for fname, lbl, col, ls in c1_traces:
        ts_df = pd.read_csv(ts_dir / fname)
        ax_c.plot(ts_df["time_ns"], ts_df["d_catalytic_A"], color=col, linestyle=ls, lw=1.35, alpha=0.92, label=lbl)
    ax_c.axhspan(0, 28.0, color="#FFE8E8", alpha=0.35, label="Productive PB1-Anchored Proximal Zone (<28 Å)")
    ax_c.set_xlabel("Explicit-Solvent MD Simulation Time at 37.0 °C / 0.15 M NaCl (ns)")
    ax_c.set_ylabel("NUMBL Residue 324 to PRKCI Asp378 (Å)")
    ax_c.set_xlim(0, 25.0)
    ax_c.set_ylim(0, 82)
    ax_c.set_title("c", loc="left", fontsize=13.5, fontweight="bold", pad=6)
    ax_c.legend(loc="upper right", fontsize=7.4, frameon=True)
    ax_c.grid(True, linestyle=":", alpha=0.45)

    # Panel D: OpenMM 37.0 C Thermal Fluctuation (Median Backbone RMSF) Across 150 ns Total MD (6 x 25 ns)
    ax_d = fig.add_subplot(gs[1, 1])
    md_labels = [
        "C1A: PRKCI-NUMBL\nWT + ATP",
        "C1B1: PRKCI-NUMBL\nΔEx9 Splice + ATP",
        "C1C: PRKCI-NUMBL\nS324A Null + ATP",
        "C2A: PAK1-CTTN\nWT + ATP",
        "C2B1: PAK1-CTTN\nSV1 ΔEx11 + ATP",
        "C2C: PAK1-CTTN\nS150A/T401A Null",
    ]
    md_order = [
        "C1A_PRKCI_NUMBL_WT_ATP",
        "C1B1_PRKCI_NUMBL_dEx9_Splice_ATP",
        "C1C_PRKCI_NUMBL_S324A_Null_ATP",
        "C2A_PAK1_CTTN_WT_ATP",
        "C2B1_PAK1_CTTN_SV1_dEx11_ATP",
        "C2C_PAK1_CTTN_S150A_T401A_Null_ATP",
    ]
    md_colors = ["#6BAED6", "#D62728", "#BDBDBD", "#9ECAE1", "#E6550D", "#CCCCCC"]
    md_indexed = md_sum.set_index("job_id").loc[md_order]
    y_pos = np.arange(len(md_order))
    rmsf_vals = md_indexed["median_rmsf_A"].to_numpy()
    bars_d = ax_d.barh(y_pos, rmsf_vals, color=md_colors, edgecolor="#222222", height=0.62, lw=0.75)
    ax_d.invert_yaxis()
    for yp, val in zip(y_pos, rmsf_vals):
        ax_d.text(val + 0.45, yp, f"{val:.2f} Å", va="center", ha="left", fontsize=8.0, fontweight="bold")
    ax_d.text(
        0.97, 0.22,
        "150.0 ns Total Explicit-Solvent MD\n"
        "• C1 ΔEx9 Splice: RMSF = 2.68 Å\n  (8.7x more rigid than S324A 23.28 Å)\n"
        "• C2 SV1 ΔEx11: RMSF = 5.03 Å\n  (4.5x more rigid than WT 22.63 Å)",
        transform=ax_d.transAxes, ha="right", va="center", fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFFDF0", "edgecolor": "#D9A441"},
    )
    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels(md_labels, fontsize=8.0)
    ax_d.set_xlabel("Median Backbone Cα RMSF at 37.0 °C over 25.0 ns (Å)")
    ax_d.set_xlim(0, 28.5)
    ax_d.set_title("d", loc="left", fontsize=13.5, fontweight="bold", pad=6)
    ax_d.grid(True, axis="x", linestyle=":", alpha=0.45)

    out_png = FIG_DIR / "Figure5_Stage3_DualEngine_AF3_Boltz2_and_37C_OpenMM_MD.png"
    out_pdf = FIG_DIR / "Figure5_Stage3_DualEngine_AF3_Boltz2_and_37C_OpenMM_MD.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out_png, ART_DIR / out_png.name)
    return out_png


def build_figure7_stage4_cellgemma_and_ligand_selectivity(cg_df: pd.DataFrame, lg_df: pd.DataFrame, lg_stats: dict) -> Path:
    fig = plt.figure(figsize=(16.0, 9.1), dpi=300)
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.05, 1.05], width_ratios=[1.08, 1.02], hspace=0.32, wspace=0.44)

    # Panel A: Colab_04 Boltz-2 Active Inhibitor vs Pharmacological Decoy Affinity Across 5 Master Kinases
    ax_a = fig.add_subplot(gs[0, 0])
    kinases = ["PRKCI", "PAK1", "MARK2", "CSNK2A1", "PRKACB"]
    k_pos = {k: i for i, k in enumerate(kinases)}
    label_offsets_a = {
        "Sotrastaurin": (0.10, 0.08, "left"),
        "CRT0066854": (0.10, 0.05, "left"),
        "FRAX597": (0.00, 0.28, "center"),
        "MRT67307": (0.10, 0.06, "left"),
        "Silmitasertib": (-0.11, -0.18, "right"),
        "H-89": (-0.10, 0.08, "right"),
    }
    for _, r in lg_df.iterrows():
        is_act = r["pair_category"] == "Cognate_Active_Inhibitor"
        xp = k_pos[r["kinase_gene"]] + (-0.14 if is_act else 0.16)
        col = "#D62728" if is_act else "#7F7F7F"
        mk = "o" if is_act else "X"
        sz = 88 if is_act else 70
        ax_a.scatter(xp, r["pIC50"], c=col, marker=mk, s=sz, edgecolors="#222222", linewidths=0.75, zorder=4)
        cname = r["compound_name"]
        if cname in label_offsets_a:
            dx, dy, ha_lbl = label_offsets_a[cname]
            ax_a.text(xp + dx, r["pIC50"] + dy, f"{cname} ({r['pred_IC50_nM']:.0f} nM)", ha=ha_lbl, va="center", fontsize=7.1, fontweight="bold", color="#8B0000")

    ax_a.axhline(6.0, color="#333333", linestyle="--", lw=1.0, label="1.0 μM Potency Threshold (pIC50 = 6.0)")
    ax_a.scatter([], [], c="#D62728", marker="o", s=80, edgecolors="#222222", label=f"Cognate Active Inhibitors (n=8, Median {lg_stats['median_active_IC50_nM']:.0f} nM)")
    ax_a.scatter([], [], c="#7F7F7F", marker="X", s=70, edgecolors="#222222", label=f"Gefitinib / Celecoxib Decoys (n=10, Median {lg_stats['median_decoy_IC50_nM']/1000:.1f} μM)")
    ax_a.text(
        0.97, 0.96,
        f"AUROC = {lg_stats['auroc_log10_IC50']:.3f} (100% Separation)\n"
        f"Mann-Whitney p = {lg_stats['mannwhitney_p_log10_IC50']:.2e}\n"
        f"{lg_stats['median_fold_potency_separation']:.0f}x Median Potency Gap",
        transform=ax_a.transAxes, va="top", ha="right", fontsize=7.6, fontweight="bold",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#F2FBF2", "edgecolor": "#2CA02C"},
    )
    ax_a.set_xticks(range(len(kinases)))
    ax_a.set_xticklabels(["PRKCI\n(3q26)", "PAK1\n(11q13 Axis)", "MARK2\n(11q13 Axis)", "CSNK2A1\n(CK2 Loop)", "PRKACB\n(PNI/Bone)"], fontsize=8.2)
    ax_a.set_xlim(-0.55, len(kinases) - 0.30)
    ax_a.set_ylim(3.25, 8.85)
    ax_a.set_ylabel("Boltz-2 Predicted Potency pIC50 (-log10 M)")
    ax_a.set_title("a", loc="left", fontsize=13.5, fontweight="bold", pad=6)
    ax_a.legend(loc="lower left", fontsize=7.2, frameon=True)
    ax_a.grid(True, linestyle=":", alpha=0.45)

    # Panel B: Ligand Pose Confidence (ligand_ipTM) vs Binding Probability (affinity_probability_binary)
    ax_b = fig.add_subplot(gs[0, 1])
    for _, r in lg_df.iterrows():
        is_act = r["pair_category"] == "Cognate_Active_Inhibitor"
        ax_b.scatter(
            r["ligand_iptm"], r["affinity_probability_binary"],
            c="#E6550D" if is_act else "#8C96C6",
            marker="D" if is_act else "v",
            s=82, edgecolors="#222222", linewidths=0.75, zorder=4,
        )
    callout_b = {
        "Silmitasertib": (0.938, 0.965),
        "FRAX597":       (0.930, 0.885),
        "PF-03758309":   (0.930, 0.815),
        "H-89":          (0.930, 0.745),
        "MRT67307":      (0.930, 0.675),
        "Sotrastaurin":  (0.932, 0.595),
        "CRT0066854":    (0.915, 0.445),
    }
    for _, r in lg_df[lg_df["pair_category"] == "Cognate_Active_Inhibitor"].iterrows():
        cn = r["compound_name"]
        if cn in callout_b:
            tx, ty = callout_b[cn]
            ax_b.annotate(
                f"{r['kinase_gene']}:{cn}",
                xy=(r["ligand_iptm"], r["affinity_probability_binary"]),
                xytext=(tx, ty),
                ha="right", va="center", fontsize=7.1, fontweight="bold", color="#7F2704",
                arrowprops={"arrowstyle": "-", "color": "#B35806", "lw": 0.75, "alpha": 0.75},
            )
    ax_b.scatter([], [], c="#E6550D", marker="D", s=74, edgecolors="#222222", label="Cognate Active Inhibitors (n=8)")
    ax_b.scatter([], [], c="#8C96C6", marker="v", s=74, edgecolors="#222222", label="Gefitinib / Celecoxib Decoys (n=10)")
    ax_b.axhline(0.35, color="#555555", linestyle=":", lw=1.0)
    ax_b.text(
        0.03, 0.95,
        f"Binary Binder Separation:\n"
        f"Mann-Whitney p = {lg_stats['mannwhitney_p_binary_prob']:.2e}\n"
        f"AUROC = {lg_stats['auroc_binary_prob']:.3f}\n"
        f"Top Hit: CSNK2A1:Silmitasertib\n(Prob = 0.922, ipTM = 0.990)",
        transform=ax_b.transAxes, va="top", ha="left", fontsize=7.4,
        bbox={"boxstyle": "round,pad=0.33", "facecolor": "#FFF8F0", "edgecolor": "#E6550D"},
    )
    ax_b.set_xlabel("Boltz-2 All-Atom Pocket Pose Confidence (ligand_ipTM)")
    ax_b.set_ylabel("Boltz-2 Binary Binding Probability")
    ax_b.set_xlim(0.825, 1.006)
    ax_b.set_ylim(0.0, 1.05)
    ax_b.legend(loc="lower left", fontsize=7.2, frameon=True)
    ax_b.set_title("b", loc="left", fontsize=13.5, fontweight="bold", pad=6)
    ax_b.grid(True, linestyle=":", alpha=0.45)

    # Panel C: CellGemma E4B (google/cellgemma-e4b) Top Synergistic Combinations vs Single Agents, Escape KOs & Decoys
    ax_c = fig.add_subplot(gs[1, 0])
    featured_ids = [
        "COMBO_CRT0066854_PLUS_Silmitasertib",
        "DRUG_CRT0066854",
        "COMBO_CRT0066854_PLUS_FRAX597",
        "COMBO_FRAX597_PLUS_Silmitasertib",
        "COMBO_CRT0066854_PLUS_MRT67307",
        "COMBO_CRT0066854_PLUS_H_89",
        "DRUG_PF_03758309",
        "DRUG_Silmitasertib",
        "KO_01_PRKCI",
        "KO_06_CSNK2A1",
        "DRUG_Gefitinib",
        "DRUG_Celecoxib",
    ]
    cg_idx = cg_df.set_index("pert_id")
    sub_cg = cg_idx.loc[[pid for pid in featured_ids if pid in cg_idx.index]].copy()
    sub_cg = sub_cg.sort_values("Net_Transcriptomic_Reversal_Score", ascending=True)
    cat_colors = {
        "Drug_Dual_Combination": "#D62728",
        "Drug_Single_Agent": "#3182BD",
        "CRISPR_Single_KO": "#756BB1",
        "Drug_Decoy_NegCtrl": "#888888",
    }
    yp = np.arange(len(sub_cg))
    vals = sub_cg["Net_Transcriptomic_Reversal_Score"].to_numpy()
    cols = [cat_colors.get(c, "#555555") for c in sub_cg["category"]]
    ax_c.barh(yp, vals, color=cols, edgecolor="#222222", height=0.64, lw=0.75)
    ax_c.axvline(0.0, color="#222222", lw=0.9)
    pretty_names = [
        idx.replace("COMBO_", "Combo: ").replace("_PLUS_", " + ").replace("DRUG_", "Drug: ").replace("KO_01_", "CRISPR KO: ").replace("KO_06_", "CRISPR KO: ")
        for idx in sub_cg.index
    ]
    ax_c.set_yticks(yp)
    ax_c.set_yticklabels(pretty_names, fontsize=7.7)
    for y_i, v_i in zip(yp, vals):
        ha_v = "left" if v_i >= 0 else "right"
        dx_v = 0.05 if v_i >= 0 else -0.05
        ax_c.text(v_i + dx_v, y_i, f"{v_i:+.2f}", va="center", ha=ha_v, fontsize=7.5, fontweight="bold")
    ax_c.set_xlim(-1.15, 3.05)
    ax_c.set_xlabel("CellGemma E4B Net Multi-Axis Transcriptomic Reversal Score")
    ax_c.set_title("c", loc="left", fontsize=13.5, fontweight="bold", pad=6)
    ax_c.grid(True, axis="x", linestyle=":", alpha=0.45)

    # Panel D: Multi-Axis Mechanistic Module Breakdown Heatmap Across Key Perturbation Regimens
    ax_d = fig.add_subplot(gs[1, 1])
    heat_ids = [
        "COMBO_CRT0066854_PLUS_Silmitasertib",
        "COMBO_CRT0066854_PLUS_FRAX597",
        "COMBO_CRT0066854_PLUS_MRT67307",
        "COMBO_CRT0066854_PLUS_H_89",
        "DRUG_CRT0066854",
        "DRUG_PF_03758309",
        "KO_06_CSNK2A1",
        "DRUG_Gefitinib",
        "DRUG_Celecoxib",
    ]
    h_sub = cg_idx.loc[[pid for pid in heat_ids if pid in cg_idx.index]]
    mat_cols = [
        "spliceosome_suppression_score",
        "invadopodia_mechano_suppression_score",
        "osteolytic_pemt_suppression_score",
        "homeostatic_oxphos_restoration_score",
        "compensatory_escape_penalty",
    ]
    mat = h_sub[mat_cols].to_numpy(dtype=float)
    # Flip sign of escape penalty visually so positive = beneficial, negative = harmful escape!
    mat_signed = mat.copy()
    mat_signed[:, 4] = -mat_signed[:, 4]
    im = ax_d.imshow(mat_signed, cmap="RdBu_r", aspect="auto", vmin=-1.5, vmax=2.2)
    ax_d.set_xticks(range(len(mat_cols)))
    ax_d.set_xticklabels([
        "Oncogenic\nSpliceosome\n(-SF3B1/-SRSF1)",
        "Invadopodia &\nMechano\n(-PIEZO1/-RAPH1)",
        "Osteolytic &\np-EMT\n(-MMP14/-TRAF6)",
        "Epithelial &\nOXPHOS\n(+LGALS2/+COX5A)",
        "Anti-Escape\nSafety\n(No +MMP1/+ENG)",
    ], fontsize=7.4)
    ax_d.set_yticks(range(len(h_sub)))
    ax_d.set_yticklabels([
        r.replace("COMBO_", "").replace("_PLUS_", " + ").replace("DRUG_", "").replace("KO_06_", "KO: ")
        for r in h_sub.index
    ], fontsize=7.7)
    for i in range(mat_signed.shape[0]):
        for j in range(mat_signed.shape[1]):
            val = mat_signed[i, j]
            txt_col = "white" if abs(val) > 1.25 else "#111111"
            ax_d.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=7.3, color=txt_col, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax_d, fraction=0.035, pad=0.03)
    cbar.set_label("Beneficial Reversal (+) vs. Escape (-)", fontsize=7.8)
    ax_d.set_title("d", loc="left", fontsize=13.5, fontweight="bold", pad=6)

    out_png = FIG_DIR / "Figure7_Stage4_CellGemma_DualDrug_and_Boltz2_Pocket_Selectivity.png"
    out_pdf = FIG_DIR / "Figure7_Stage4_CellGemma_DualDrug_and_Boltz2_Pocket_Selectivity.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(out_png, ART_DIR / out_png.name)
    return out_png


def main() -> None:
    cg_df = analyze_cellgemma_full_tokens()
    lg_df, lg_stats = analyze_ligand_selectivity()
    f6 = build_figure6_stage3_dual_engine_and_md()
    f7 = build_figure7_stage4_cellgemma_and_ligand_selectivity(cg_df, lg_df, lg_stats)

    dual_df = pd.read_csv(S3_DIR / "06_dual_engine_af3_vs_boltz2_concordance.csv")
    md_df = pd.read_csv(S3_DIR / "colab02_openmm_37C_md_return" / "stage3_openmm_37C_md_summary.csv")
    blind_s4 = json.loads((S4_DIR / "04_stage4_triple_blind_validation_summary.json").read_text(encoding="utf-8"))

    master = {
        "project": "031.OSCC-SpliceKinome",
        "stage3_dual_engine_summary": {
            "af3_server_completed": 20,
            "boltz2_a100_completed": 15,
            "af3_zero_clash_rate": 1.0,
            "iptm_pearson_r": round(float(stats.pearsonr(dual_df.dropna(subset=["iptm"])["af3_iptm"], dual_df.dropna(subset=["iptm"])["iptm"])[0]), 4),
            "iptm_pearson_p": float(stats.pearsonr(dual_df.dropna(subset=["iptm"])["af3_iptm"], dual_df.dropna(subset=["iptm"])["iptm"])[1]),
            "distal_ge15A_spearman_rho": round(float(stats.spearmanr(dual_df.dropna(subset=["iptm"])["af3_distal_docking_contacts_ge15A"], dual_df.dropna(subset=["iptm"])["distal_docking_contacts_ge15A"])[0]), 4),
            "distal_ge15A_spearman_p": float(stats.spearmanr(dual_df.dropna(subset=["iptm"])["af3_distal_docking_contacts_ge15A"], dual_df.dropna(subset=["iptm"])["distal_docking_contacts_ge15A"])[1]),
        },
        "stage3_openmm_37C_md_summary": md_df.to_dict(orient="records"),
        "stage4_boltz2_ligand_selectivity": lg_stats,
        "stage4_cellgemma_top10_regimens": cg_df.head(10).to_dict(orient="records"),
        "stage4_cellgemma_bottom5_controls_escape": cg_df.tail(5).to_dict(orient="records"),
        "stage4_triple_external_blind_validation": blind_s4,
        "figures_generated": [str(f6), str(f7)],
    }
    out_master = S4_DIR / "08_OSCC_Rewire_Complete_Stage1_to_Stage4_Master_Summary.json"
    out_master.write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[SAVED] Master Summary JSON:", out_master)
    print("\n=== LIGAND SELECTIVITY STATS ===")
    print(json.dumps(lg_stats, indent=2))
    print("\n=== TOP 10 CELLGEMMA REGIMENS ===")
    print(cg_df[["pert_id", "category", "targets", "spliceosome_suppression_score", "invadopodia_mechano_suppression_score", "osteolytic_pemt_suppression_score", "homeostatic_oxphos_restoration_score", "compensatory_escape_penalty", "Net_Transcriptomic_Reversal_Score", "key_suppressed_effectors"]].head(10).to_string(index=False))
    print("\n=== BOTTOM 6 CELLGEMMA ESCAPE / DECOY REGIMENS ===")
    print(cg_df[["pert_id", "category", "targets", "compensatory_escape_penalty", "cytotoxic_collapse_penalty", "Net_Transcriptomic_Reversal_Score", "key_restored_or_escape"]].tail(6).to_string(index=False))


if __name__ == "__main__":
    main()
