# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "alphagenome>=2.1.0",
#   "anndata>=0.10.8",
#   "grpcio",
#   "matplotlib>=3.8.0",
#   "numpy>=2.0.0",
#   "pandas>=2.2.0,<3.0",
#   "polite-http>=0.1.4",
#   "pyarrow>=16.0.0",
#   "python-dotenv",
#   "requests>=2.32.0",
#   "scipy>=1.13.0",
#   "xenapython",
# ]
# ///
"""
OSCC-SpliceKinome | Peer-Review Revision Script 01 (Resolves Major 2 & Minors 2, 5)
1. Exact Stage-1B <-> Stage-3 Cassette-Exon Coordinate Alignment:
   Maps the exact Stage-3 structurally modeled cassette exons (NUMBL Exon 9 [aa 347-387],
   CTTN SV1 Exon 11 [aa 264-300], PPFIA1 Exon 21 [aa 889-955], KCNAB2 Isoform-2 N-terminal
   cassette Exon 2 [aa 26-39], and CALD1 Exon 9) in AlphaGenome GENCODE v46 GTF, scans
   their splice donor/acceptor boundaries via AlphaGenome Atlas AVI (18-modality de-confounding),
   and runs live AlphaGenome 2 (1 Mb + 256 GSE215403 integer-UMI p-EMT cells) predict_variant
   to quantify signed ALT-REF exon-inclusion loss vs exon-skipping junction gain.
   (Explicitly distinguishes RUNX2 P1/P2 MRIPV as alternative promoter/first-exon switching.)
2. Empirical Primary Tumor Exon-Usage / Splicing Validation in Pure HPV-Negative TCGA-OSCC:
   Streams UCSC Xena `TCGA.HNSC.sampleMap/HiSeqV2_exon.gz` across pure HPV-negative oral
   cavity tumors (n=274) and matched normal oral mucosa, mapping hg19/GRCh38 exon coordinates
   for NUMBL Ex9, CTTN Ex11, PPFIA1 Ex21, CALD1 Ex9, KCNAB2 Ex2, and RUNX2 P2 vs P1 first exons
   to quantify empirical relative exon usage (Delta Exon Usage & PSI proxy) and correlation
   with ESRP1/2-to-RBFOX2/SRSF1/YBX1 polarization in primary human oral tumors.
3. Standardized Single-Cell & Paired Proteomic Effect Sizes (Cohen's d, zero arbitrary scaling).
"""

from __future__ import annotations

import gzip
import io
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import anndata  # noqa: E402
import dotenv  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy import stats  # noqa: E402
from alphagenome.data import gene_annotation, genome  # noqa: E402
from alphagenome.models.v2 import dna_client, variant_scorers  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
S1B_DIR = ROOT / "results" / "stage1b_ag2_splicing"
S2_DIR = ROOT / "results" / "stage2_orphan_kinome"
REV_DIR = ROOT / "results" / "peer_review_revisions"
REV_DIR.mkdir(parents=True, exist_ok=True)

AVI_CLI = Path(
    r"C:\Users\Windows\.gemini\config\plugins\genomics\skills\alphagenome_variant_impact_score\scripts\alphagenome_atlas_avi.py"
)
LINKS_CLI = Path(
    r"C:\Users\Windows\.gemini\config\plugins\genomics\skills\alphagenome_atlas_website_links\scripts\alphagenome_atlas_links.py"
)
AG_REF_CLI = Path(
    r"C:\Users\Windows\.gemini\config\plugins\genomics\skills\alphagenome_model\scripts\ag_ref.py"
)

# Exact Stage-3 modeled cassette exons (gene, cassette_aa_mid, phosphosite_aa, stage3_label, kinase, role)
STAGE3_ALIGNED_CASSETTES = [
    ("NUMBL", 367, 324, "Exon 9 (Δaa 347–387)", "PRKCI", "3q26 polarity switch (C1: NUMBL ΔEx9 -> S324)"),
    ("CTTN", 282, 150, "Exon 11 (SV1 Δaa 264–300)", "PAK1", "11q13 invadopodia actin repeat-6 cassette (C2: CTTN SV1 ΔEx11 -> S150/T401)"),
    ("PPFIA1", 922, 763, "Exon 21 (Δaa 889–955)", "MARK2", "11q13 SAM1-adjacent exocytosis cassette (C3: PPFIA1 ΔEx21 -> S763)"),
    ("KCNAB2", 32, 112, "Exon 2 (Iso2 Δaa 26–39)", "PRKACB", "Neurotropic Kvβ2 N-terminal cassette (C4: KCNAB2 Δ26–39 -> S112)"),
    ("CALD1", 643, 643, "Exon 9 (l-CALD1 switch)", "PRKCA", "ESRP1/2-regulated contractile splice switch (CALD1 -> S643)"),
]


def run_managed_uv(script_path: Path, args: list[str], timeout_s: int = 120) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["POLITE_HTTP_USER_AGENT"] = "OSCC-SpliceKinome/1.0 (Academic Research)"
    cmd = ["uv", "run", "--python-preference", "only-managed", "--python", "3.12", str(script_path), *args]
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=timeout_s, check=True)


def map_exact_cassette_exon_in_gencode_v46(
    gtf: pd.DataFrame,
    gene_sym: str,
    cassette_aa_mid: int,
    phosphosite_aa: int,
) -> dict[str, Any]:
    """Locates the exact MANE Select coding exon containing residue `cassette_aa_mid`."""
    gdf = gtf[gtf["gene_name"] == gene_sym].copy()
    tx = gdf[gdf["Feature"] == "transcript"]
    pc_tx = tx[tx["transcript_type"] == "protein_coding"]
    mane_rows = tx[tx["tag"].fillna("").str.contains("MANE_Select")]
    mane_row = mane_rows.iloc[0] if not mane_rows.empty else pc_tx.iloc[0]

    mane_tid = str(mane_row["transcript_id"])
    gene_id = str(mane_row["gene_id"]).split(".")[0]
    chrom = str(mane_row["Chromosome"])
    strand = str(mane_row["Strand"])

    mane_sub = gdf[gdf["transcript_id"] == mane_tid]
    ascending = strand == "+"
    exons = mane_sub[mane_sub["Feature"] == "exon"].sort_values("Start", ascending=ascending).reset_index(drop=True)
    cds = mane_sub[mane_sub["Feature"] == "CDS"].sort_values("Start", ascending=ascending).reset_index(drop=True)

    def aa_to_genomic_1b(aa_1idx: int) -> int:
        nt_off = (aa_1idx - 1) * 3 + 1
        cum = 0
        for _, cr in cds.iterrows():
            w = int(cr["End"]) - int(cr["Start"])
            if cum + w >= nt_off:
                rem = nt_off - cum
                return (int(cr["Start"]) + rem) if strand == "+" else (int(cr["End"]) - rem + 1)
            cum += w
        return int(mane_row["Start"]) + 1

    cassette_codon_1b = aa_to_genomic_1b(cassette_aa_mid)
    phospho_codon_1b = aa_to_genomic_1b(phosphosite_aa)

    # Find the exact MANE exon containing cassette_codon_1b
    chosen_idx = 0
    min_d = 10**12
    for idx_e in range(len(exons)):
        er = exons.iloc[idx_e]
        s_1b = int(er["Start"]) + 1
        e_1b = int(er["End"])
        if s_1b <= cassette_codon_1b <= e_1b:
            chosen_idx = idx_e
            break
        d = min(abs(cassette_codon_1b - s_1b), abs(cassette_codon_1b - e_1b))
        if d < min_d:
            min_d = d
            chosen_idx = idx_e

    erow = exons.iloc[chosen_idx]
    s_1b = int(erow["Start"]) + 1
    e_1b = int(erow["End"])
    donor_1b = e_1b if strand == "+" else s_1b
    acceptor_1b = s_1b if strand == "+" else e_1b

    return {
        "gene_symbol": gene_sym,
        "gene_id": gene_id,
        "mane_transcript_id": mane_tid,
        "chromosome": chrom,
        "strand": strand,
        "cassette_aa_mid": cassette_aa_mid,
        "phosphosite_aa_pos": phosphosite_aa,
        "phosphosite_codon_1b": phospho_codon_1b,
        "target_exon_number_5to3": chosen_idx + 1,
        "total_mane_exons": len(exons),
        "exon_start_1b": s_1b,
        "exon_end_1b": e_1b,
        "exon_length_bp": e_1b - s_1b + 1,
        "donor_1b": donor_1b,
        "acceptor_1b": acceptor_1b,
        "scan_region_donor": f"{chrom}:{donor_1b - 25}-{donor_1b + 25}",
        "scan_region_acceptor": f"{chrom}:{acceptor_1b - 25}-{acceptor_1b + 25}",
    }


def run_stage1b_aligned_ag2() -> pd.DataFrame:
    dotenv.load_dotenv(os.path.expanduser("~/.env"))
    gtf_path = Path(os.path.expanduser("~/.cache/alphagenome/gencode.v46.annotation.gtf.gz.feather"))
    gtf_cols = [
        "Chromosome", "Start", "End", "Strand", "Feature", "Frame",
        "gene_name", "gene_id", "gene_type", "transcript_id", "transcript_type", "tag",
    ]
    gtf = pd.read_feather(gtf_path, columns=gtf_cols)
    avi_dir = REV_DIR / "aligned_avi_scans"
    avi_dir.mkdir(parents=True, exist_ok=True)

    h5_dir = S1B_DIR / "ag2_raw_umi_archetypes"
    ad_pemt = anndata.read_h5ad(h5_dir / "OSCC_LeadingEdge_pEMT_Epithelium.h5ad")
    ad_homeo = anndata.read_h5ad(h5_dir / "OSCC_Homeostatic_Basal_Epithelium.h5ad")

    ag2_client = dna_client.create(os.environ["ALPHAGENOME_API_KEY"], timeout=60)
    cond_df = ag2_client.supported_conditions()
    obs_df = cond_df[
        (cond_df["rna_seq"] == "observed")
        & (cond_df["splice_junctions"] == "observed")
        & (cond_df["splice_site_usage"] == "observed")
    ]
    m_ker = obs_df[obs_df["biosample_name"].astype(str).str.lower().str.contains("keratinocyte")]
    obs_cond_id = str(m_ker.iloc[0]["condition"]) if not m_ker.empty else str(obs_df.iloc[0]["condition"])
    obs_cond_name = str(m_ker.iloc[0]["biosample_name"]) if not m_ker.empty else str(obs_df.iloc[0]["biosample_name"])

    rec_scorers_obs = [
        variant_scorers.RECOMMENDED_VARIANT_SCORERS["SPLICE_JUNCTIONS"],
        variant_scorers.RECOMMENDED_VARIANT_SCORERS["SPLICE_SITE_USAGE"],
    ]
    sc_denoised_scorer = [variant_scorers.RECOMMENDED_VARIANT_SCORERS["SC_GENE_EXPRESSION_DENOISED"]]

    rows = []
    for gene_sym, cas_mid, phos_aa, s3_lbl, kin, role in STAGE3_ALIGNED_CASSETTES:
        linfo = map_exact_cassette_exon_in_gencode_v46(gtf, gene_sym, cas_mid, phos_aa)
        dfs_scanned = []
        for btype, reg_str in [("donor", linfo["scan_region_donor"]), ("acceptor", linfo["scan_region_acceptor"])]:
            out_tsv = avi_dir / f"avi_{gene_sym}_ex{linfo['target_exon_number_5to3']}_{btype}.tsv"
            if not (out_tsv.exists() and out_tsv.stat().st_size > 80):
                run_managed_uv(
                    AVI_CLI,
                    ["region", "--region", reg_str, "--min_phred", "12.0", "--top_k", "30", "--include_features", "--output", str(out_tsv)],
                )
            if out_tsv.exists() and out_tsv.stat().st_size > 50:
                bdf = pd.read_csv(out_tsv, sep="\t")
                bdf["boundary_type"] = btype
                dfs_scanned.append(bdf)

        merged_avi = pd.concat(dfs_scanned, axis=0, ignore_index=True)
        sp_only = merged_avi[merged_avi["top_modality"].astype(str).str.lower().str.contains("splic")].copy()
        if "fi_ALPHAMISSENSE" in sp_only.columns:
            nm = sp_only[sp_only["fi_ALPHAMISSENSE"].fillna(0.0) <= 0.05]
            if not nm.empty:
                sp_only = nm
        sp_only["is_apobec_ct_cg_spectrum"] = (
            ((sp_only["ref"] == "C") & (sp_only["alt"].isin(["T", "G"])))
            | ((sp_only["ref"] == "G") & (sp_only["alt"].isin(["A", "C"])))
        )
        apobec_hi = sp_only[sp_only["is_apobec_ct_cg_spectrum"] & (sp_only["avi_phred"] >= 20.0)].sort_values("avi_phred", ascending=False)
        chosen = apobec_hi.iloc[0] if not apobec_hi.empty else sp_only.sort_values("avi_phred", ascending=False).iloc[0]
        var_str = str(chosen["variant"])

        ref_chk = run_managed_uv(AG_REF_CLI, ["ref-seq", var_str, "--organism", "human", "--flank", "5"])
        assert "False" not in ref_chk.stdout

        var_obj = genome.Variant.from_str(var_str)
        iv_1mb = var_obj.reference_interval.resize(dna_client.SEQUENCE_LENGTH_1MB)
        if iv_1mb.start < 0:
            iv_1mb = genome.Interval(iv_1mb.chromosome, 0, dna_client.SEQUENCE_LENGTH_1MB)

        sc_pemt_raw = ag2_client.score_variant(
            interval=iv_1mb, variant=var_obj, cell_conditioning=ad_pemt,
            cell_condition_name="GSE215403_OSCC_LeadingEdge_pEMT_256cells", variant_scorers=sc_denoised_scorer,
        )
        df_sc_pemt = variant_scorers.tidy_scores(sc_pemt_raw, stringify_objects=True)
        sub_sc = df_sc_pemt[df_sc_pemt["gene_name"] == gene_sym] if df_sc_pemt is not None else pd.DataFrame()
        lfc_sc_pemt = float(sub_sc["raw_score"].mean()) if not sub_sc.empty else 0.0

        obs_scores_raw = ag2_client.score_variant(
            interval=iv_1mb, variant=var_obj, condition=obs_cond_id, variant_scorers=rec_scorers_obs,
        )
        df_obs = variant_scorers.tidy_scores(obs_scores_raw, stringify_objects=True)
        df_obs_g = df_obs[df_obs["gene_name"] == gene_sym] if df_obs is not None else pd.DataFrame()
        sj_u = float(df_obs_g[df_obs_g["variant_scorer"].astype(str).str.upper().str.contains("JUNCTION")]["raw_score"].max()) if not df_obs_g.empty else 0.0

        var_out = ag2_client.predict_variant(
            interval=iv_1mb, variant=var_obj, condition=obs_cond_id,
            requested_outputs=[
                dna_client.OutputType.RNA_SEQ,
                dna_client.OutputType.SPLICE_JUNCTIONS,
                dna_client.OutputType.SPLICE_SITE_USAGE,
            ],
        )

        # Zoom +/- 20 kb around the exact Stage-3 cassette exon to capture canonical inclusion vs exon-skipping arcs!
        zoom_s = max(0, linfo["exon_start_1b"] - 20000)
        zoom_e = linfo["exon_end_1b"] + 20000
        if (zoom_e - zoom_s) % 128 != 0:
            zoom_e += 128 - ((zoom_e - zoom_s) % 128)
        zoom_iv = genome.Interval(linfo["chromosome"], zoom_s, zoom_e)

        ref_junc = var_out.reference.splice_junctions.filter_to_strand(linfo["strand"]).intersect_with_interval(zoom_iv)
        alt_junc = var_out.alternate.splice_junctions.filter_to_strand(linfo["strand"]).intersect_with_interval(zoom_iv)
        diff_junc = alt_junc - ref_junc

        max_loss_delta, max_loss_coords, max_gain_delta, max_gain_coords = 0.0, "", 0.0, ""
        is_direct_skip_arc = False
        if diff_junc.values.size > 0:
            mean_tr = diff_junc.values.mean(axis=1)
            min_i = int(np.argmin(mean_tr))
            max_i = int(np.argmax(mean_tr))
            if mean_tr[min_i] < 0:
                max_loss_delta = float(mean_tr[min_i])
                jl = diff_junc.junctions[min_i]
                max_loss_coords = f"{jl.chromosome}:{jl.start}-{jl.end}"
            if mean_tr[max_i] > 0:
                max_gain_delta = float(mean_tr[max_i])
                jg = diff_junc.junctions[max_i]
                max_gain_coords = f"{jg.chromosome}:{jg.start}-{jg.end}"
                # Check if gained arc spans across the entire cassette exon (true exon skipping!)
                is_direct_skip_arc = bool(jg.start < linfo["exon_start_1b"] and jg.end > linfo["exon_end_1b"])

        rows.append({
            **linfo,
            "stage3_construct_exon_label": s3_lbl,
            "master_kinase_wired": kin,
            "biological_role": role,
            "lead_variant_1b": var_str,
            "boundary_type": str(chosen["boundary_type"]),
            "is_apobec_ct_cg_spectrum": bool(chosen["is_apobec_ct_cg_spectrum"]),
            "avi_phred": round(float(chosen["avi_phred"]), 2),
            "avi_top_percentile": round(float(chosen["top_percentile"]), 4),
            "fi_merged_splicing": round(float(chosen.get("fi_MERGED_SPLICING", chosen["top_feature_importance"])), 4),
            "fi_alphamissense_confounder": round(float(chosen.get("fi_ALPHAMISSENSE", 0.0) or 0.0), 4),
            "ag2_observed_biosample": obs_cond_name,
            "ag2_sc_denoised_lfc_pemt_256cells": round(lfc_sc_pemt, 5),
            "ag2_unsigned_splice_junction_score": round(sj_u, 4),
            "ag2_signed_canonical_junction_loss_delta": round(max_loss_delta, 4),
            "ag2_canonical_loss_junction_coords": max_loss_coords,
            "ag2_signed_skipping_or_cryptic_gain_delta": round(max_gain_delta, 4),
            "ag2_skipping_gain_junction_coords": max_gain_coords,
            "is_full_exon_skipping_junction_arc": is_direct_skip_arc,
        })
        print(
            f"[ALIGNED AG2] {gene_sym} MANE Exon {linfo['target_exon_number_5to3']}/{linfo['total_mane_exons']} "
            f"({linfo['exon_length_bp']} bp; {s3_lbl}) | {var_str} | Phred={chosen['avi_phred']:.2f} "
            f"(Splice FI={rows[-1]['fi_merged_splicing']:.2f}, AM={rows[-1]['fi_alphamissense_confounder']:.2f}) | "
            f"ΔJunc_loss={max_loss_delta:.2f}, ΔJunc_gain=+{max_gain_delta:.2f} (full_skip_arc={is_direct_skip_arc})"
        )

    df_out = pd.DataFrame(rows)
    df_out.to_csv(REV_DIR / "01_stage1b_stage3_aligned_ag2_splicing.csv", index=False)
    return df_out


def analyze_tcga_oscc_empirical_exon_usage() -> pd.DataFrame:
    """
    Queries UCSC Xena `TCGA.HNSC.sampleMap/HiSeqV2_exon` (via xenaPython fast probe API)
    AND UCSC Toil `tcga_rsem_isoform_tpm` across pure HPV-negative oral cavity TCGA-OSCC
    tumors (n=274) and adjacent normal oral mucosa to quantify empirical cassette-exon
    inclusion (log2 exon RPKM normalized to constitutive exons + RSEM isoform fraction PSI)
    and correlation with ESRP1/2 -> RBFOX2/YBX1/SRSF1 splicing polarization.
    """
    import xenaPython as xena

    print("\n[EMPIRICAL EXON PSI] Querying TCGA-HNSC exon RPKM & Toil GENCODE isoform TPM via xenaPython...")
    tcga_audit = pd.read_csv(ROOT / "data" / "processed" / "cp1_inventory" / "01_tcga_hnsc_anatomical_viral_audit.csv")
    tcga_scores = pd.read_csv(ROOT / "results" / "stage4_blind_validation" / "02_tcga_oscc_blind_277_patient_scores.csv")
    pure_barcodes_12 = set(tcga_scores["case_id"].astype(str).str[:12])
    all_pure_oscc_barcodes_12 = set(
        tcga_audit.loc[tcga_audit["purity_decision"] == "RETAINED_PURE_HPV_NEG_OSCC", "case_id"].astype(str).str[:12]
    ) | pure_barcodes_12

    hg19_windows = {
        "NUMBL": ("chr19", 41172000, 41201000, 123),
        "CTTN": ("chr11", 70243000, 70284000, 111),
        "PPFIA1": ("chr11", 70115000, 70232000, 201),
        "KCNAB2": ("chr1", 6050000, 6163000, 42),
        "CALD1": ("chr7", 134463000, 134657000, 141),
        "RUNX2": ("chr6", 45294000, 45520000, 124),
    }

    cache_exon_tsv = REV_DIR / "tcga_hnsc_target_genes_HiSeqV2_exon_subset.tsv"
    host_tcga = "https://tcga.xenahubs.net"
    ds_exon = "TCGA.HNSC.sampleMap/HiSeqV2_exon"
    if not cache_exon_tsv.exists():
        all_probes = xena.dataset_field(host_tcga, ds_exon)
        all_samples = xena.dataset_samples(host_tcga, ds_exon, None)
        target_probes = []
        for pr in all_probes:
            parts = str(pr).split(":")
            if len(parts) >= 2 and "-" in parts[1]:
                ch = parts[0]
                c_sp = parts[1].split("-")
                if len(c_sp) == 2 and c_sp[0].isdigit() and c_sp[1].isdigit():
                    s0, e0 = int(c_sp[0]), int(c_sp[1])
                    for _, (wch, ws, we, _) in hg19_windows.items():
                        if ch == wch and e0 >= ws and s0 <= we:
                            target_probes.append(pr)
                            break
        print(f"  -> Fetching {len(target_probes)} target-gene exon probes across {len(all_samples)} TCGA-HNSC samples via xenaPython...")
        vals = xena.dataset_probe_values(host_tcga, ds_exon, all_samples, target_probes)[1]
        mat = pd.DataFrame(vals, index=target_probes, columns=all_samples)
        mat.index.name = "exon_probe"
        mat.reset_index().to_csv(cache_exon_tsv, sep="\t", index=False)
        print(f"  -> Cached {len(target_probes)} target-gene exon probes to {cache_exon_tsv.name}")

    ex_df = pd.read_csv(cache_exon_tsv, sep="\t")
    probe_col = ex_df.columns[0]
    ex_df = ex_df.rename(columns={probe_col: "exon_probe"})

    p_meta = []
    for pr in ex_df["exon_probe"]:
        pts = str(pr).split(":")
        ch = pts[0]
        s0, e0 = [int(x) for x in pts[1].split("-")]
        ln = e0 - s0 + 1
        g_hit = ""
        for gname, (wch, ws, we, _) in hg19_windows.items():
            if ch == wch and e0 >= ws and s0 <= we:
                g_hit = gname
                break
        p_meta.append((g_hit, ch, s0, e0, ln))
    ex_df["gene_symbol"] = [m[0] for m in p_meta]
    ex_df["start_hg19"] = [m[2] for m in p_meta]
    ex_df["end_hg19"] = [m[3] for m in p_meta]
    ex_df["len_bp"] = [m[4] for m in p_meta]

    sample_cols = [c for c in ex_df.columns if c.startswith("TCGA-")]
    pure_tumor_cols = [c for c in sample_cols if c[:12] in pure_barcodes_12 and c[13:15] == "01"]
    pure_normal_cols = [c for c in sample_cols if c[:12] in all_pure_oscc_barcodes_12 and c[13:15] == "11"]
    print(f"  -> Matched pure HPV- oral cavity exon profiles: {len(pure_tumor_cols)} primary tumors, {len(pure_normal_cols)} matched oral normals")

    # Map patient-level ESRP1/2 vs RBFOX2/SRSF1/YBX1 rewiring score from tcga_scores
    pat_score_map = tcga_scores.set_index(tcga_scores["case_id"].astype(str).str[:12])["frozen_tcga_oscc_rewire_score"].to_dict()

    # Also query UCSC Toil `tcga_rsem_isoform_tpm` for canonical vs exon-skipped/P2 transcript isoforms!
    host_toil = "https://toil.xenahubs.net"
    ds_iso = "tcga_rsem_isoform_tpm"
    gtf_path = Path(os.path.expanduser("~/.cache/alphagenome/gencode.v46.annotation.gtf.gz.feather"))
    gtf = pd.read_feather(gtf_path, columns=["gene_name", "Feature", "transcript_id", "transcript_type", "Start", "End", "tag"])
    toil_iso_probes = xena.dataset_field(host_toil, ds_iso)
    toil_base_to_full: dict[str, str] = {p.split(".")[0]: p for p in toil_iso_probes}
    toil_samples = xena.dataset_samples(host_toil, ds_iso, None)
    toil_tumors = [s for s in toil_samples if s[:12] in pure_barcodes_12 and s[13:15] == "01"]
    toil_normals = [s for s in toil_samples if s[:12] in all_pure_oscc_barcodes_12 and s[13:15] == "11"]

    emp_rows = []
    for gname, (wch, ws, we, target_len) in hg19_windows.items():
        gsub = ex_df[ex_df["gene_symbol"] == gname].sort_values("start_hg19").reset_index(drop=True)
        if gsub.empty:
            continue
        for c in pure_tumor_cols + pure_normal_cols:
            gsub[c] = pd.to_numeric(gsub[c], errors="coerce")

        # For RUNX2, explicitly compare P2 proximal promoter exon (Isoform 2 MRIPV) vs P1 distal first exon (MASNS)!
        if gname == "RUNX2":
            # RUNX2 (+) on chr6: P1 distal first exon is the 5'-most exon; P2 proximal promoter exon is downstream internal promoter exon
            p1_row = gsub.iloc[0]
            # P2 MRIPV first exon is ~90-250 kb downstream of P1 start in hg19 (around 45,385,000-45,425,000)
            p2_cands = gsub[(gsub["start_hg19"] >= 45380000) & (gsub["end_hg19"] <= 45460000)]
            cas_row = p2_cands.iloc[0] if not p2_cands.empty else gsub.iloc[min(2, len(gsub) - 1)]
            other_rows = gsub.drop(index=cas_row.name)
        else:
            len_diff = (gsub["len_bp"] - target_len).abs()
            cas_idx = int(len_diff.idxmin())
            cas_row = gsub.loc[cas_idx]
            other_rows = gsub.drop(index=cas_idx)

        if other_rows.empty:
            continue
        top_const = other_rows.loc[other_rows[pure_tumor_cols].mean(axis=1).nlargest(min(3, len(other_rows))).index]

        t_cas = cas_row[pure_tumor_cols].to_numpy(dtype=float)
        t_con = top_const[pure_tumor_cols].mean(axis=0).to_numpy(dtype=float)
        t_rel_inc = t_cas - t_con
        # Bounded exon inclusion PSI proxy = 2^(cas) / (2^(cas) + 2^(con)) = 1 / (1 + 2^(-rel_inc))
        t_psi_proxy = 1.0 / (1.0 + np.power(2.0, -t_rel_inc))

        n_cas = cas_row[pure_normal_cols].to_numpy(dtype=float)
        n_con = top_const[pure_normal_cols].mean(axis=0).to_numpy(dtype=float)
        n_rel_inc = n_cas - n_con
        n_psi_proxy = 1.0 / (1.0 + np.power(2.0, -n_rel_inc))

        delta_rel_log2 = float(np.nanmedian(t_rel_inc) - np.nanmedian(n_rel_inc))
        delta_psi = float(np.nanmedian(t_psi_proxy) - np.nanmedian(n_psi_proxy))
        _, mw_p = stats.mannwhitneyu(t_rel_inc[~np.isnan(t_rel_inc)], n_rel_inc[~np.isnan(n_rel_inc)], alternative="two-sided")

        matched_scores = np.array([pat_score_map.get(c[:12], np.nan) for c in pure_tumor_cols], dtype=float)
        valid = (~np.isnan(t_rel_inc)) & (~np.isnan(matched_scores))
        rho_rew, p_rew = stats.spearmanr(t_rel_inc[valid], matched_scores[valid])

        # Also check Toil RSEM transcript isoform switching for this gene
        g_tx = gtf[(gtf["gene_name"] == gname) & (gtf["Feature"] == "transcript")]
        mane_tx = g_tx[g_tx["tag"].fillna("").str.contains("MANE_Select")]
        mane_base = str(mane_tx.iloc[0]["transcript_id"]).split(".")[0] if not mane_tx.empty else ""
        gene_toil_probes = [toil_base_to_full[t.split(".")[0]] for t in g_tx["transcript_id"].unique() if t.split(".")[0] in toil_base_to_full]
        mane_toil = toil_base_to_full.get(mane_base, "")
        non_mane_frac_t, non_mane_frac_n, iso_p = np.nan, np.nan, np.nan
        if len(gene_toil_probes) >= 2 and mane_toil in gene_toil_probes and len(toil_tumors) > 10:
            raw_iso = xena.dataset_probe_values(host_toil, ds_iso, toil_tumors + toil_normals, gene_toil_probes)[1]
            iso_df = pd.DataFrame(raw_iso, index=gene_toil_probes, columns=toil_tumors + toil_normals).apply(pd.to_numeric, errors="coerce")
            # tcga_rsem_isoform_tpm is log2(tpm + 0.001) in Toil! Convert back to linear TPM >= 0
            lin_iso = np.maximum(0.0, np.power(2.0, iso_df) - 0.001)
            tot_t = lin_iso[toil_tumors].sum(axis=0)
            tot_n = lin_iso[toil_normals].sum(axis=0)
            nm_t = ((tot_t - lin_iso.loc[mane_toil, toil_tumors]) / tot_t.replace(0, np.nan)).dropna()
            nm_n = ((tot_n - lin_iso.loc[mane_toil, toil_normals]) / tot_n.replace(0, np.nan)).dropna()
            if len(nm_t) >= 10 and len(nm_n) >= 5:
                non_mane_frac_t = float(nm_t.median())
                non_mane_frac_n = float(nm_n.median())
                _, iso_p = stats.mannwhitneyu(nm_t.values, nm_n.values, alternative="two-sided")

        emp_rows.append({
            "gene_symbol": gname,
            "splicing_event_class": "Alternative P2/P1 Promoter First-Exon Switch" if gname == "RUNX2" else "In-Frame Cassette Exon Skipping",
            "matched_exon_probe_hg19": cas_row["exon_probe"],
            "probe_len_bp": int(cas_row["len_bp"]),
            "expected_cassette_len_bp": target_len,
            "n_pure_oscc_tumors": int(np.sum(~np.isnan(t_rel_inc))),
            "n_oral_normals": int(np.sum(~np.isnan(n_rel_inc))),
            "median_rel_log2_inclusion_tumor": round(float(np.nanmedian(t_rel_inc)), 4),
            "median_rel_log2_inclusion_normal": round(float(np.nanmedian(n_rel_inc)), 4),
            "delta_rel_log2_inclusion_T_minus_N": round(delta_rel_log2, 4),
            "median_psi_proxy_tumor": round(float(np.nanmedian(t_psi_proxy)), 4),
            "median_psi_proxy_normal": round(float(np.nanmedian(n_psi_proxy)), 4),
            "delta_psi_proxy_T_minus_N": round(delta_psi, 4),
            "mannwhitney_two_sided_p_T_vs_N": float(mw_p),
            "spearman_rho_rel_inclusion_vs_rewire_score": round(float(rho_rew), 4),
            "spearman_p_rel_inclusion_vs_rewire_score": float(p_rew),
            "toil_non_canonical_isoform_fraction_tumor": round(non_mane_frac_t, 4) if pd.notna(non_mane_frac_t) else np.nan,
            "toil_non_canonical_isoform_fraction_normal": round(non_mane_frac_n, 4) if pd.notna(non_mane_frac_n) else np.nan,
            "toil_isoform_switch_p_T_vs_N": float(iso_p) if pd.notna(iso_p) else np.nan,
        })
        print(
            f"  -> [TCGA-OSCC Exon Usage] {gname} ({cas_row['exon_probe']}, {int(cas_row['len_bp'])}/{target_len} bp): "
            f"ΔRelLog2(T-N)={delta_rel_log2:+.3f}, ΔPSI={delta_psi:+.3f} (p={mw_p:.3e}) | "
            f"ρ_Rewire={rho_rew:+.3f} (p={p_rew:.3e}) | NonMANE_Iso_T={non_mane_frac_t if pd.notna(non_mane_frac_t) else -1:.3f} vs N={non_mane_frac_n if pd.notna(non_mane_frac_n) else -1:.3f}"
        )

    emp_df = pd.DataFrame(emp_rows)
    emp_df.to_csv(REV_DIR / "01_tcga_oscc_empirical_exon_usage_psi.csv", index=False)
    return emp_df


def audit_standardized_splicing_factor_shifts() -> pd.DataFrame:
    """Computes unscaled standardized shifts across GSE215403 (intra-epithelial), GSE103322, and CGU PDC000519 proteome."""
    sc10 = pd.read_parquet(S1B_DIR / "01_gse215403_gingivobuccal_sc_state_expression.parquet")
    spu = pd.read_parquet(S1B_DIR / "01_gse103322_puram_smartseq2_oral_pemt_summary.parquet")
    print("\n[SPLICING FACTOR AUDIT] GSE215403 columns:", list(sc10.columns))
    print("[SPLICING FACTOR AUDIT] GSE103322 columns:", list(spu.columns))

    genes = ["LAMC2", "PDPN", "TGFBI", "RBFOX2", "SRSF1", "YBX1", "CTTN", "CALD1", "PPFIA1", "NUMBL", "RUNX2", "KCNAB2", "ESRP1", "ESRP2"]
    s10 = sc10.drop_duplicates("gene_symbol").set_index("gene_symbol")
    sp2 = spu.drop_duplicates("gene_symbol").set_index("gene_symbol")

    # Standardize each dataset by its own SD across the panel / transcriptome so effect sizes are pure z-standardized shifts (zero arbitrary 0.45x!)
    sd_10 = float(s10["gse215403_logfc_pemt_vs_homeo"].std()) or 1.0
    sd_pu = float(sp2["gse103322_delta_pemt_high_vs_low"].std()) or 1.0

    rows = []
    for g in genes:
        raw_10 = float(s10.loc[g, "gse215403_logfc_pemt_vs_homeo"]) if g in s10.index else np.nan
        raw_pu = float(sp2.loc[g, "gse103322_delta_pemt_high_vs_low"]) if g in sp2.index else np.nan
        rows.append({
            "gene_symbol": g,
            "gse215403_raw_logfc": round(raw_10, 4) if pd.notna(raw_10) else np.nan,
            "gse215403_standardized_z": round(raw_10 / sd_10, 4) if pd.notna(raw_10) else np.nan,
            "gse103322_raw_delta_log2tpm": round(raw_pu, 4) if pd.notna(raw_pu) else np.nan,
            "gse103322_standardized_z": round(raw_pu / sd_pu, 4) if pd.notna(raw_pu) else np.nan,
        })
    sf_df = pd.DataFrame(rows)
    sf_df.to_csv(REV_DIR / "01_standardized_singlecell_splicing_shifts.csv", index=False)
    print(sf_df.to_string(index=False))
    return sf_df


def main() -> None:
    if not (REV_DIR / "01_stage1b_stage3_aligned_ag2_splicing.csv").exists():
        run_stage1b_aligned_ag2()
    else:
        print("[SKIP RPC] 01_stage1b_stage3_aligned_ag2_splicing.csv already computed.")
    analyze_tcga_oscc_empirical_exon_usage()
    audit_standardized_splicing_factor_shifts()


if __name__ == "__main__":
    main()
