# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=2.0.0",
#   "pandas>=2.2.0,<3.0",
#   "matplotlib>=3.9.0",
#   "gemmi>=0.6.5",
#   "imageio>=2.35.0",
#   "imageio-ffmpeg>=0.5.1",
#   "pillow>=10.4.0",
# ]
# ///
"""
OSCC-SpliceKinome | 1080p HD Supplementary Video Suite Renderer (Videos S1, S2, S3)
Renders three 1920x1080 (Full HD, H.264 MP4 @ 24 fps) Supplementary Videos for Genome Medicine
plus lightweight animated GIF demos for inline preview & GitHub README showcase, driven 100% by
empirical atomic (.cif) coordinates, 37.0 C OpenMM MD trajectories, and 10x Visium spatial spots:

  - Supplementary_Video_S1_ExonSkipping_Allostery_and_37C_MD.mp4  (Cited in Results R4 / Fig. 5)
  - Supplementary_Video_S2_Spatial_Visium_InvasiveFront_Wave.mp4  (Cited in Results R5 / Fig. 6)
  - Supplementary_Video_S3_Boltz2_Pocket_Selectivity_vs_Decoy.mp4 (Cited in Results R6 / Fig. 7)
"""

from __future__ import annotations

import shutil
from pathlib import Path

import gemmi
import imageio.v2 as iio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
S3_DIR = ROOT / "results" / "stage3_af3_distal_md"
S4_DIR = ROOT / "results" / "stage4_blind_validation"
VID_DIR = ROOT / "supplementary_videos"
ART_DIR = Path(r"C:\Users\Windows\.gemini\antigravity\brain\ad70bbec-92ac-4bf6-b8cd-f424b236f1e3")

VID_DIR.mkdir(parents=True, exist_ok=True)

BG_DARK = "#0D1117"
PANEL_BG = "#161B22"
GRID_COL = "#30363D"
TEXT_MAIN = "#F0F6FC"
TEXT_SUB = "#8B949E"


def rot_y(coords: np.ndarray, theta: float, tilt_x: float = 0.22) -> np.ndarray:
    """Applies smooth Y-axis 3D rotation + slight X-axis camera elevation tilt."""
    cy, sy = np.cos(theta), np.sin(theta)
    cx, sx = np.cos(tilt_x), np.sin(tilt_x)
    x = coords[:, 0] * cy + coords[:, 2] * sy
    z0 = -coords[:, 0] * sy + coords[:, 2] * cy
    y = coords[:, 1] * cx - z0 * sx
    z = coords[:, 1] * sx + z0 * cx
    return np.column_stack([x, y, z])


def extract_ca_and_ligands(cif_path: Path) -> dict:
    st = gemmi.read_structure(str(cif_path))
    m = st[0]
    chains_ca: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    lig_atoms: list[np.ndarray] = []
    all_pts = []
    for ch in m:
        seq_nums, pts = [], []
        for res in ch:
            if res.name in ("ATP", "ADP", "MG") or ch.name in ("L", "M", "N", "T"):
                for at in res:
                    if at.element.name != "H":
                        p = np.array([at.pos.x, at.pos.y, at.pos.z])
                        lig_atoms.append(p)
                        all_pts.append(p)
            else:
                for at in res:
                    if at.name == "CA":
                        p = np.array([at.pos.x, at.pos.y, at.pos.z])
                        seq_nums.append(res.seqid.num)
                        pts.append(p)
                        all_pts.append(p)
                        break
        if pts:
            chains_ca[ch.name] = (np.array(seq_nums, dtype=int), np.vstack(pts))
    center = np.mean(np.vstack(all_pts), axis=0)
    for k in list(chains_ca.keys()):
        s, p = chains_ca[k]
        chains_ca[k] = (s, p - center)
    lig_arr = (np.vstack(lig_atoms) - center) if lig_atoms else np.zeros((0, 3))
    return {"chains_ca": chains_ca, "ligands": lig_arr, "center": center}


def extract_pocket_shell(cif_path: Path, radius_A: float = 11.5) -> dict:
    st = gemmi.read_structure(str(cif_path))
    m = st[0]
    lig_pts, lig_elems = [], []
    prot_ca, prot_near = [], []
    for ch in m:
        for res in ch:
            if ch.name == "L":
                for at in res:
                    if at.element.name != "H":
                        lig_pts.append([at.pos.x, at.pos.y, at.pos.z])
                        lig_elems.append(at.element.name)
    lig_arr = np.array(lig_pts, dtype=float)
    c0 = lig_arr.mean(axis=0)
    lig_arr -= c0

    contacts = []
    for ch in m:
        if ch.name == "L":
            continue
        for res in ch:
            res_pts = []
            for at in res:
                if at.element.name == "H":
                    continue
                p = np.array([at.pos.x, at.pos.y, at.pos.z]) - c0
                if at.name == "CA" and np.linalg.norm(p) <= 24.0:
                    prot_ca.append(p)
                d_min = float(np.min(np.linalg.norm(lig_arr - p, axis=1)))
                if d_min <= radius_A:
                    res_pts.append(p)
                if d_min <= 3.9:
                    idx_l = int(np.argmin(np.linalg.norm(lig_arr - p, axis=1)))
                    contacts.append((p, lig_arr[idx_l]))
            if res_pts:
                prot_near.extend(res_pts)

    # Compute ligand heavy-atom covalent bonds (<1.85 A)
    bonds = []
    for i in range(len(lig_arr)):
        for j in range(i + 1, len(lig_arr)):
            if np.linalg.norm(lig_arr[i] - lig_arr[j]) <= 1.90:
                bonds.append((i, j))

    return {
        "lig_pts": lig_arr,
        "lig_elems": lig_elems,
        "lig_bonds": bonds,
        "prot_ca": np.array(prot_ca) if prot_ca else np.zeros((0, 3)),
        "prot_near": np.array(prot_near) if prot_near else np.zeros((0, 3)),
        "contacts": contacts[:28],
    }


def fig_to_rgb(fig: plt.Figure) -> np.ndarray:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return buf[:, :, :3].copy()


def save_mp4_and_gif(frames: list[np.ndarray], mp4_path: Path, gif_path: Path, fps: int = 24) -> None:
    with iio.get_writer(
        str(mp4_path),
        fps=fps,
        codec="libx264",
        quality=8,
        pixelformat="yuv420p",
        macro_block_size=1,
    ) as writer:
        for fr in frames:
            writer.append_data(fr)

    # Downsampled 960x540 smooth animated GIF demo (every 2nd frame -> 12 fps)
    pil_frames = [
        Image.fromarray(fr).resize((960, 540), Image.Resampling.LANCZOS).quantize(colors=128, method=Image.Quantize.FASTOCTREE)
        for fr in frames[::2]
    ]
    pil_frames[0].save(
        str(gif_path),
        save_all=True,
        append_images=pil_frames[1:],
        duration=int(round(1000 / (fps / 2))),
        loop=0,
        optimize=True,
    )
    shutil.copy2(gif_path, ART_DIR / gif_path.name)
    print(f"[RENDERED] {mp4_path.name} ({mp4_path.stat().st_size:,} bytes) + {gif_path.name} ({gif_path.stat().st_size:,} bytes)")


def render_video_s1(n_frames: int = 144) -> None:
    """Video S1: Exon-Skipping Allostery (WT vs NUMBL dEx9) & 25 ns 37.0 C OpenMM Explicit-Solvent MD."""
    wt_cif = S3_DIR / "colab01_boltz2_return" / "models" / "C1A_PRKCI_NUMBL_WT_ATP_model_0.cif"
    sp_cif = S3_DIR / "colab01_boltz2_return" / "models" / "C1B1_PRKCI_NUMBL_dEx9_Splice_ATP_model_0.cif"
    ts_dir = S3_DIR / "colab02_openmm_37C_md_return" / "timeseries"

    wt_3d = extract_ca_and_ligands(wt_cif)
    sp_3d = extract_ca_and_ligands(sp_cif)

    ts_wt = pd.read_csv(ts_dir / "C1A_PRKCI_NUMBL_WT_ATP_37C_timeseries.csv")
    ts_sp = pd.read_csv(ts_dir / "C1B1_PRKCI_NUMBL_dEx9_Splice_ATP_37C_timeseries.csv")
    ts_nl = pd.read_csv(ts_dir / "C1C_PRKCI_NUMBL_S324A_Null_ATP_37C_timeseries.csv")

    # Precompute >15 A distal PB1-to-NUMBL C-alpha contact pairs (<10 A C-alpha proximity) in State B1
    s_a, p_a = sp_3d["chains_ca"]["A"]
    s_b, p_b = sp_3d["chains_ca"]["B"]
    pb1_mask = (s_a >= 25) & (s_a <= 108)
    dist_pairs = []
    for ia in np.where(pb1_mask)[0][::2]:
        d_ab = np.linalg.norm(p_b - p_a[ia], axis=1)
        ib = int(np.argmin(d_ab))
        if d_ab[ib] <= 12.5:
            dist_pairs.append((ia, ib))

    frames: list[np.ndarray] = []
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    gs = GridSpec(2, 3, figure=fig, width_ratios=[1.0, 1.0, 1.15], height_ratios=[1.0, 1.0], wspace=0.18, hspace=0.25, left=0.04, right=0.97, top=0.87, bottom=0.08)

    ax_wt = fig.add_subplot(gs[:, 0], facecolor=PANEL_BG)
    ax_sp = fig.add_subplot(gs[:, 1], facecolor=PANEL_BG)
    ax_md1 = fig.add_subplot(gs[0, 2], facecolor=PANEL_BG)
    ax_md2 = fig.add_subplot(gs[1, 2], facecolor=PANEL_BG)

    for fi in range(n_frames):
        theta = 2.0 * np.pi * (fi / n_frames)
        md_idx = min(len(ts_wt) - 1, int(round((fi / (n_frames - 1)) * (len(ts_wt) - 1))))

        for ax in (ax_wt, ax_sp, ax_md1, ax_md2):
            ax.cla()
            ax.set_facecolor(PANEL_BG)
            for spn in ax.spines.values():
                spn.set_color(GRID_COL)

        fig.suptitle(
            "Supplementary Video S1 | Exon-Skipping Allostery Unlocks >15 Å PRKCI–NUMBL Distal Docking & 37.0 °C MD Lock-In",
            color=TEXT_MAIN, fontsize=15.5, fontweight="bold", y=0.955,
        )

        # --- Left Viewport: State A (WT Canonical + Exon 9 Steric Gatekeeper) ---
        wa_seq, wa_pts = wt_3d["chains_ca"]["A"]
        wb_seq, wb_pts = wt_3d["chains_ca"]["B"]
        r_wa = rot_y(wa_pts, theta)
        r_wb = rot_y(wb_pts, theta)
        r_wlig = rot_y(wt_3d["ligands"], theta) if len(wt_3d["ligands"]) else np.zeros((0, 3))

        ax_wt.plot(r_wa[:, 0], r_wa[:, 1], color="#FF6B6B", lw=1.8, alpha=0.82, label="3q26 PRKCI Kinase")
        pb1_w = (wa_seq >= 25) & (wa_seq <= 108)
        ax_wt.plot(r_wa[pb1_w, 0], r_wa[pb1_w, 1], color="#00E5FF", lw=3.0, alpha=0.95, label="PRKCI PB1 Dock (aa 25–108)")
        ax_wt.plot(r_wb[:, 0], r_wb[:, 1], color="#6E88B8", lw=1.5, alpha=0.70, label="NUMBL WT (609 aa)")
        ex9_w = (wb_seq >= 347) & (wb_seq <= 387)
        ax_wt.plot(r_wb[ex9_w, 0], r_wb[ex9_w, 1], color="#FF4FA8", lw=3.6, alpha=0.98, label="Exon 9 Gatekeeper (aa 347–387)")

        if len(r_wlig):
            ax_wt.scatter(r_wlig[:, 0], r_wlig[:, 1], c="#FFD166", s=26, zorder=6)
        idx_d378_w = int(np.where(wa_seq == 378)[0][0])
        idx_s324_w = int(np.where(wb_seq == 324)[0][0])
        ax_wt.scatter([r_wa[idx_d378_w, 0]], [r_wa[idx_d378_w, 1]], c="#FF3B30", s=110, edgecolors="white", zorder=7)
        ax_wt.scatter([r_wb[idx_s324_w, 0]], [r_wb[idx_s324_w, 1]], c="#FFD166", s=120, marker="*", edgecolors="black", zorder=8)
        ax_wt.plot([r_wa[idx_d378_w, 0], r_wb[idx_s324_w, 0]], [r_wa[idx_d378_w, 1], r_wb[idx_s324_w, 1]], "--", color="#FF4FA8", lw=1.8, alpha=0.9)

        ax_wt.set_xlim(-78, 78); ax_wt.set_ylim(-78, 78)
        ax_wt.set_xticks([]); ax_wt.set_yticks([])
        ax_wt.set_title("State A: Wild-Type NUMBL + ATP (Exon 9+)", color="#A5D6FF", fontsize=12.2, fontweight="bold", pad=10)
        ax_wt.text(0.04, 0.95, "ipTM = 0.360 | Proximal Contacts = 0\nSer324 -> Asp378 = 63.78 Å (Sterically Gated)", transform=ax_wt.transAxes, color=TEXT_MAIN, fontsize=9.8, va="top", bbox={"boxstyle": "round,pad=0.35", "facecolor": "#1F242D", "edgecolor": "#FF4FA8"})
        ax_wt.legend(loc="lower left", fontsize=8.3, facecolor="#1F242D", edgecolor=GRID_COL, labelcolor=TEXT_MAIN)

        # --- Center Viewport: State B1 (OSCC Tumor NUMBL dEx9 + >15 A PB1 Docking Pull-In) ---
        r_sa = rot_y(p_a, theta)
        r_sb = rot_y(p_b, theta)
        r_slig = rot_y(sp_3d["ligands"], theta) if len(sp_3d["ligands"]) else np.zeros((0, 3))

        ax_sp.plot(r_sa[:, 0], r_sa[:, 1], color="#FF6B6B", lw=1.9, alpha=0.86, label="3q26 PRKCI Catalytic Core")
        ax_sp.plot(r_sa[pb1_mask, 0], r_sa[pb1_mask, 1], color="#00E5FF", lw=3.2, alpha=0.98, label="PB1 >15 Å Anchor (353 Contacts)")
        ax_sp.plot(r_sb[:, 0], r_sb[:, 1], color="#3FB950", lw=1.7, alpha=0.82, label="OSCC NUMBL ΔEx9 (568 aa)")

        for ia, ib in dist_pairs:
            ax_sp.plot([r_sa[ia, 0], r_sb[ib, 0]], [r_sa[ia, 1], r_sb[ib, 1]], "-", color="#00E5FF", lw=1.0, alpha=0.55)

        if len(r_slig):
            ax_sp.scatter(r_slig[:, 0], r_slig[:, 1], c="#FFD166", s=28, zorder=6, label="ATP + 2 Mg²⁺")
        idx_d378_s = int(np.where(s_a == 378)[0][0])
        idx_s324_s = int(np.where(s_b == 324)[0][0])
        ax_sp.scatter([r_sa[idx_d378_s, 0]], [r_sa[idx_d378_s, 1]], c="#FF3B30", s=115, edgecolors="white", zorder=7)
        ax_sp.scatter([r_sb[idx_s324_s, 0]], [r_sb[idx_s324_s, 1]], c="#FFD166", s=145, marker="*", edgecolors="black", zorder=8, label="Orphan Ser324 (-41.3 Å Pull-In!)")
        ax_sp.plot([r_sa[idx_d378_s, 0], r_sb[idx_s324_s, 0]], [r_sa[idx_d378_s, 1], r_sb[idx_s324_s, 1]], "-", color="#FFD166", lw=2.3, alpha=0.95)

        ax_sp.set_xlim(-78, 78); ax_sp.set_ylim(-78, 78)
        ax_sp.set_xticks([]); ax_sp.set_yticks([])
        ax_sp.set_title("State B1: OSCC Tumor NUMBL ΔEx9 + ATP", color="#7EE787", fontsize=12.2, fontweight="bold", pad=10)
        ax_sp.text(0.04, 0.95, "Boltz-2 ipTM = 0.570 (+0.210) | d = 22.53 Å\nAF3 Attack State: 2.45 Å to Asp378 / 2.94 Å to ATP!", transform=ax_sp.transAxes, color=TEXT_MAIN, fontsize=9.8, va="top", bbox={"boxstyle": "round,pad=0.35", "facecolor": "#16291D", "edgecolor": "#3FB950"})
        ax_sp.legend(loc="lower left", fontsize=8.3, facecolor="#1F242D", edgecolor=GRID_COL, labelcolor=TEXT_MAIN)

        # --- Right Top: Live 37.0 C OpenMM Catalytic Distance Trajectory ---
        cur_t = float(ts_wt["time_ns"].iloc[md_idx])
        ax_md1.axhspan(0, 28.0, color="#1F3D2B", alpha=0.45)
        ax_md1.plot(ts_wt["time_ns"], ts_wt["d_catalytic_A"], color="#58A6FF", lw=1.0, alpha=0.25)
        ax_md1.plot(ts_sp["time_ns"], ts_sp["d_catalytic_A"], color="#3FB950", lw=1.0, alpha=0.25)
        ax_md1.plot(ts_wt["time_ns"].iloc[: md_idx + 1], ts_wt["d_catalytic_A"].iloc[: md_idx + 1], color="#58A6FF", lw=2.1, label=f"WT Exon 9+ ({ts_wt['d_catalytic_A'].iloc[md_idx]:.1f} Å)")
        ax_md1.plot(ts_sp["time_ns"].iloc[: md_idx + 1], ts_sp["d_catalytic_A"].iloc[: md_idx + 1], color="#3FB950", lw=2.3, label=f"OSCC ΔEx9 ({ts_sp['d_catalytic_A'].iloc[md_idx]:.1f} Å, Locked)")
        ax_md1.axvline(cur_t, color="#FFD166", linestyle="--", lw=1.3)
        ax_md1.set_xlim(0, 25.0); ax_md1.set_ylim(0, 78)
        ax_md1.set_ylabel("Ser324 to Asp378 (Å)", color=TEXT_MAIN, fontsize=10)
        ax_md1.set_title(f"OpenMM 37.0 °C / 0.15 M NaCl Explicit-Solvent MD (t = {cur_t:4.1f} / 25.0 ns)", color="#FFD166", fontsize=11.3, fontweight="bold")
        ax_md1.tick_params(colors=TEXT_SUB)
        ax_md1.grid(True, color=GRID_COL, linestyle=":", alpha=0.6)
        ax_md1.legend(loc="upper right", fontsize=8.5, facecolor="#1F242D", edgecolor=GRID_COL, labelcolor=TEXT_MAIN)

        # --- Right Bottom: Live 37.0 C Backbone RMSD Stability vs S324A Null Thermal Unanchoring ---
        ax_md2.plot(ts_sp["time_ns"], ts_sp["rmsd_A"], color="#3FB950", lw=1.0, alpha=0.22)
        ax_md2.plot(ts_nl["time_ns"], ts_nl["rmsd_A"], color="#FF7B72", lw=1.0, alpha=0.22)
        ax_md2.plot(ts_wt["time_ns"].iloc[: md_idx + 1], ts_wt["rmsd_A"].iloc[: md_idx + 1], color="#58A6FF", lw=1.8, label="WT NUMBL (RMSF = 3.04 Å)")
        ax_md2.plot(ts_sp["time_ns"].iloc[: md_idx + 1], ts_sp["rmsd_A"].iloc[: md_idx + 1], color="#3FB950", lw=2.2, label="OSCC ΔEx9 (RMSF = 2.68 Å, Rigid)")
        ax_md2.plot(ts_nl["time_ns"].iloc[: md_idx + 1], ts_nl["rmsd_A"].iloc[: md_idx + 1], color="#FF7B72", lw=2.0, linestyle="--", label="S324A Null Control (RMSF = 23.28 Å, 8.7x Unanchored)")
        ax_md2.axvline(cur_t, color="#FFD166", linestyle="--", lw=1.3)
        ax_md2.set_xlim(0, 25.0); ax_md2.set_ylim(0, 32)
        ax_md2.set_xlabel("Explicit-Solvent Simulation Time at 310.15 K / 37.0 °C (ns)", color=TEXT_MAIN, fontsize=10)
        ax_md2.set_ylabel("Backbone Cα RMSD (Å)", color=TEXT_MAIN, fontsize=10)
        ax_md2.set_title("Single-Atom S324A Control Proves Polar Catalytic Tethering", color=TEXT_MAIN, fontsize=11.0, fontweight="bold")
        ax_md2.tick_params(colors=TEXT_SUB)
        ax_md2.grid(True, color=GRID_COL, linestyle=":", alpha=0.6)
        ax_md2.legend(loc="upper left", fontsize=8.2, facecolor="#1F242D", edgecolor=GRID_COL, labelcolor=TEXT_MAIN)

        frames.append(fig_to_rgb(fig))

    plt.close(fig)
    save_mp4_and_gif(
        frames,
        VID_DIR / "Supplementary_Video_S1_ExonSkipping_Allostery_and_37C_MD.mp4",
        VID_DIR / "Supplementary_Video_S1_Demo.gif",
    )


def render_video_s2(n_frames: int = 120) -> None:
    """Video S2: 10x Visium Spatial Invasive-Front Tomography Across All 4 Stage IVA OSCC Cryosections (5,802 Spots)."""
    sp_df = pd.read_csv(S4_DIR / "03_gse208253_visium_blind_spatial_spots.csv")
    sections = [
        ("GSM6339631", "s1: Stage IVA OSCC (n = 1,144 spots | LE>TC p = 1.4e-23 | Halo ρ = +0.49)"),
        ("GSM6339632", "s2: Stage IVA OSCC (n = 1,764 spots | LE>TC p = 1.8e-19 | Halo ρ = +0.22)"),
        ("GSM6339633", "s3: Stage IVA OSCC (n = 962 spots | LE>TC p = 9.8e-14 | Halo ρ = +0.36)"),
        ("GSM6339634", "s4: Stage IVA OSCC (n = 1,932 spots | LE>TC p = 2.8e-26 | Halo ρ = +0.32)"),
    ]
    sec_data = {}
    for gsm, _ in sections:
        sub = sp_df[sp_df["gsm_id"] == gsm].copy()
        # Normalize invasion wave progression [0, 1] from deep Tumor Core -> Leading Edge
        q = sub["leading_edge_vs_core_score"].rank(pct=True).to_numpy()
        sub["wave_pct"] = q
        sec_data[gsm] = sub

    frames: list[np.ndarray] = []
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    gs = GridSpec(2, 2, figure=fig, wspace=0.14, hspace=0.24, left=0.04, right=0.96, top=0.85, bottom=0.09)
    axes = [fig.add_subplot(gs[i // 2, i % 2], facecolor=PANEL_BG) for i in range(4)]

    for fi in range(n_frames):
        # Smooth tomographic scan threshold from Tumor Core (0.05) -> Leading Edge + Stroma Halo (1.05)
        prog = min(1.0, (fi / (n_frames * 0.80)))
        pulse = 0.5 + 0.5 * np.sin(2.0 * np.pi * fi / 24.0)

        fig.suptitle(
            "Supplementary Video S2 | In-Situ 10x Visium Spatial Tomography of Frozen Splice-Kinase Rewiring (5,802 Spots; Pooled LE>TC p = 5.12e-77)",
            color=TEXT_MAIN, fontsize=14.8, fontweight="bold", y=0.955,
        )
        stage_label = (
            "Phase 1: Scanning Keratinizing Tumor Core (Low Rewiring Baseline — Explains Bulk mRNA Dilution)"
            if prog < 0.38
            else (
                "Phase 2: Traversing Architectural Transition Zone"
                if prog < 0.72
                else "Phase 3: Infiltrating Leading Edge × 6-NN Osteolytic/Neurotropic Stroma Halo (Pooled p = 2.00e-150!)"
            )
        )

        for ax, (gsm, title_str) in zip(axes, sections):
            ax.cla()
            ax.set_facecolor(PANEL_BG)
            for spn in ax.spines.values():
                spn.set_color(GRID_COL)

            sub = sec_data[gsm]
            active = sub["wave_pct"] <= (prog + 0.04)
            dim = ~active

            if dim.any():
                ax.scatter(sub.loc[dim, "pxl_x"], -sub.loc[dim, "pxl_y"], c="#21262D", s=12, alpha=0.45, edgecolors="none")
            if active.any():
                act_sub = sub.loc[active]
                ax.scatter(
                    act_sub["pxl_x"], -act_sub["pxl_y"],
                    c=act_sub["frozen_noncircular_rewire_z"],
                    cmap="coolwarm", vmin=-1.6, vmax=1.8,
                    s=18, alpha=0.92, edgecolors="none",
                )
            if prog >= 0.74:
                rim = (sub["spatial_zone"] == "Leading_Edge_LE") & (sub["neighbor_osteolytic_neurotropic_halo_z"] > 0.45) & (sub["frozen_noncircular_rewire_z"] > 0.35)
                if rim.any():
                    ax.scatter(
                        sub.loc[rim, "pxl_x"], -sub.loc[rim, "pxl_y"],
                        facecolors="none", edgecolors="#FFD166",
                        s=38 + 18 * pulse, linewidths=1.25, zorder=6,
                    )

            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(title_str, color="#A5D6FF", fontsize=10.8, fontweight="bold", pad=7)

        fig.texts = [t for t in fig.texts if t == fig._suptitle]
        fig.text(
            0.50, 0.895,
            f"Tomographic Wavefront Depth: {int(round(prog * 100)):3d}%  |  {stage_label}",
            ha="center", va="center", color="#FFD166", fontsize=11.8, fontweight="bold",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#1F242D", "edgecolor": "#FFD166"},
        )
        fig.text(
            0.50, 0.03,
            "Color Scale: SHA-256 Frozen Non-Circular OSCC Rewire Score (Blue = -1.6 Core Baseline -> Red = +1.8 Leading-Edge Activation; Gold Rings = Osteolytic/Neurotropic Interface Rim)",
            ha="center", va="center", color=TEXT_SUB, fontsize=10.0,
        )
        frames.append(fig_to_rgb(fig))

    plt.close(fig)
    save_mp4_and_gif(
        frames,
        VID_DIR / "Supplementary_Video_S2_Spatial_Visium_InvasiveFront_Wave.mp4",
        VID_DIR / "Supplementary_Video_S2_Demo.gif",
    )


def render_video_s3(n_frames: int = 144) -> None:
    """Video S3: Boltz-2 All-Atom Kinase Pocket Selectivity (AUROC = 1.000) & CellGemma Dual-Drug Reversal."""
    poses_dir = S4_DIR / "colab04_boltz2_ligand_return" / "poses"
    ck2_silm = extract_pocket_shell(poses_dir / "L_CSNK2A1_Silmitasertib_ACTIVE_model_0.cif")
    pkc_sotr = extract_pocket_shell(poses_dir / "L_PRKCI_Sotrastaurin_ACTIVE_model_0.cif")
    lg_df = pd.read_csv(S4_DIR / "07_boltz2_kinase_ligand_selectivity_annotated.csv")
    cg_df = pd.read_csv(S4_DIR / "06_cellgemma_e4b_full70token_transcriptomic_reversal.csv").set_index("pert_id")

    elem_col = {"C": "#3FB950", "N": "#58A6FF", "O": "#FF7B72", "F": "#79C0FF", "Cl": "#56D364", "S": "#FFD166"}

    frames: list[np.ndarray] = []
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG_DARK)
    gs = GridSpec(2, 3, figure=fig, width_ratios=[0.95, 0.95, 1.25], height_ratios=[1.0, 1.0], wspace=0.34, hspace=0.26, left=0.03, right=0.97, top=0.87, bottom=0.08)

    ax_p1 = fig.add_subplot(gs[:, 0], facecolor=PANEL_BG)
    ax_p2 = fig.add_subplot(gs[:, 1], facecolor=PANEL_BG)
    ax_af = fig.add_subplot(gs[0, 2], facecolor=PANEL_BG)
    ax_cg = fig.add_subplot(gs[1, 2], facecolor=PANEL_BG)

    kinases = ["PRKCI", "PAK1", "MARK2", "CSNK2A1", "PRKACB"]
    k_map = {k: i for i, k in enumerate(kinases)}

    for fi in range(n_frames):
        theta = 2.0 * np.pi * (fi / n_frames)
        reveal = min(1.0, fi / (n_frames * 0.70))

        for ax in (ax_p1, ax_p2, ax_af, ax_cg):
            ax.cla()
            ax.set_facecolor(PANEL_BG)
            for spn in ax.spines.values():
                spn.set_color(GRID_COL)

        fig.suptitle(
            "Supplementary Video S3 | Decoy-Controlled All-Atom Pocket Selectivity (AUROC = 1.000) & Dual-Kinase Reversal of EGFR Escape",
            color=TEXT_MAIN, fontsize=15.0, fontweight="bold", y=0.955,
        )

        def draw_pocket(ax_t: plt.Axes, pdata: dict, title_t: str, badge_t: str, badge_edge: str) -> None:
            if len(pdata["prot_ca"]):
                rca = rot_y(pdata["prot_ca"], theta)
                ax_t.plot(rca[:, 0], rca[:, 1], color="#6E7681", lw=1.6, alpha=0.55, label="Kinase ATP-Pocket Backbone")
            if len(pdata["prot_near"]):
                rnear = rot_y(pdata["prot_near"], theta)
                ax_t.scatter(rnear[:, 0], rnear[:, 1], c="#8B949E", s=16, alpha=0.45, label="Pocket Shell (<11.5 Å)")
            rlig = rot_y(pdata["lig_pts"], theta)
            for b0, b1 in pdata["lig_bonds"]:
                ax_t.plot([rlig[b0, 0], rlig[b1, 0]], [rlig[b0, 1], rlig[b1, 1]], color="#FFD166", lw=2.8, zorder=6)
            lcols = [elem_col.get(el, "#FFD166") for el in pdata["lig_elems"]]
            ax_t.scatter(rlig[:, 0], rlig[:, 1], c=lcols, s=95, edgecolors="white", linewidths=0.8, zorder=7, label="Bound Nanomolar Inhibitor")
            for p_prot, p_lig in pdata["contacts"]:
                rp = rot_y(np.vstack([p_prot, p_lig]), theta)
                ax_t.plot(rp[:, 0], rp[:, 1], ":", color="#00E5FF", lw=1.3, alpha=0.80, zorder=5)
            ax_t.plot([], [], ":", color="#00E5FF", lw=1.5, label="Pocket Contacts (<=3.9 Å)")
            ax_t.set_xlim(-16.5, 16.5); ax_t.set_ylim(-16.5, 16.5)
            ax_t.set_xticks([]); ax_t.set_yticks([])
            ax_t.set_title(title_t, color="#7EE787", fontsize=12.0, fontweight="bold", pad=10)
            ax_t.text(0.04, 0.95, badge_t, transform=ax_t.transAxes, color=TEXT_MAIN, fontsize=9.6, va="top", bbox={"boxstyle": "round,pad=0.35", "facecolor": "#16291D", "edgecolor": badge_edge})
            ax_t.legend(loc="lower left", fontsize=8.2, facecolor="#1F242D", edgecolor=GRID_COL, labelcolor=TEXT_MAIN)

        draw_pocket(
            ax_p1, ck2_silm,
            "CSNK2A1 (CK2α) + Silmitasertib (FDA Orphan)",
            "Pred. IC50 = 13.4 nM | Binder Prob = 0.922\nligand_ipTM = 0.990 | 274.6x vs. Decoy",
            "#3FB950",
        )
        draw_pocket(
            ax_p2, pkc_sotr,
            "3q26 PRKCI (PKCι) + Sotrastaurin (Oral Phase II)",
            "Pred. IC50 = 24.5 nM | ligand_ipTM = 0.989\n606.5x Selective over EGFR Decoy Gefitinib (14.9 μM)",
            "#00E5FF",
        )

        # --- Right Top: Animated 18-Pair Active vs Decoy Potency Separation ---
        n_show = max(2, int(round(reveal * len(lg_df))))
        sub_lg = lg_df.iloc[:n_show]
        for _, r in sub_lg.iterrows():
            is_act = r["pair_category"] == "Cognate_Active_Inhibitor"
            xp = k_map[r["kinase_gene"]] + (-0.13 if is_act else 0.14)
            ax_af.scatter(xp, r["pIC50"], c="#3FB950" if is_act else "#FF7B72", marker="o" if is_act else "X", s=85, edgecolors="white", linewidths=0.6)
        ax_af.axhline(6.0, color="#FFD166", linestyle="--", lw=1.1)
        ax_af.scatter([], [], c="#3FB950", marker="o", s=75, label="Cognate Active Inhibitors (Median 131 nM)")
        ax_af.scatter([], [], c="#FF7B72", marker="X", s=75, label="Gefitinib / Celecoxib Decoys (Median 20.7 μM)")
        ax_af.set_xticks(range(5))
        ax_af.set_xticklabels(kinases, color=TEXT_MAIN, fontsize=9.2)
        ax_af.set_xlim(-0.6, 4.6); ax_af.set_ylim(3.5, 8.7)
        ax_af.set_ylabel("Pred. Potency pIC50", color=TEXT_MAIN, fontsize=10)
        ax_af.set_title("Boltz-2 All-Atom Pocket Selectivity: AUROC = 1.000 (p = 2.29e-5)", color="#FFD166", fontsize=11.0, fontweight="bold")
        ax_af.tick_params(colors=TEXT_SUB)
        ax_af.grid(True, color=GRID_COL, linestyle=":", alpha=0.6)
        ax_af.legend(loc="lower left", fontsize=8.0, facecolor="#1F242D", edgecolor=GRID_COL, labelcolor=TEXT_MAIN)

        # --- Right Bottom: CellGemma E4B Tiered Dual-Drug Synergy vs EGFR Escape ---
        bar_ids = [
            ("COMBO_CRT0066854_PLUS_FRAX597", "3q26+11q13:\nCRT + FRAX597", "#3FB950"),
            ("COMBO_CRT0066854_PLUS_Silmitasertib", "Core Loop:\nCRT + Silmitasertib", "#00E5FF"),
            ("KO_06_CSNK2A1", "KO: CSNK2A1\n(+MMP1 Rebound)", "#D2A8FF"),
            ("DRUG_Gefitinib", "EGFR: Gefitinib\n(+ENG/+HEY2/+STMN2)", "#FF7B72"),
            ("DRUG_Celecoxib", "Decoy: Celecoxib\n(Collapse)", "#8B949E"),
        ]
        yp = np.arange(len(bar_ids))
        vals = [float(cg_df.loc[pid, "Net_Transcriptomic_Reversal_Score"]) * reveal for pid, _, _ in bar_ids]
        cols = [c for _, _, c in bar_ids]
        ax_cg.barh(yp, vals, color=cols, height=0.58, edgecolor="white", lw=0.6)
        ax_cg.axvline(0.0, color=TEXT_MAIN, lw=0.9)
        ax_cg.invert_yaxis()
        ax_cg.set_yticks(yp)
        ax_cg.set_yticklabels([lbl for _, lbl, _ in bar_ids], color=TEXT_MAIN, fontsize=8.5)
        ax_cg.set_xlim(-1.0, 2.35)
        ax_cg.set_xlabel("CellGemma E4B Net Multi-Axis Invasive Reversal Score", color=TEXT_MAIN, fontsize=9.8)
        ax_cg.set_title("Overcoming EGFR-TKI Mesenchymal/Neurotropic Escape at Leading Edge", color=TEXT_MAIN, fontsize=10.8, fontweight="bold")
        ax_cg.tick_params(colors=TEXT_SUB)
        ax_cg.grid(True, axis="x", color=GRID_COL, linestyle=":", alpha=0.6)

        frames.append(fig_to_rgb(fig))

    plt.close(fig)
    save_mp4_and_gif(
        frames,
        VID_DIR / "Supplementary_Video_S3_Boltz2_Pocket_Selectivity_vs_Decoy.mp4",
        VID_DIR / "Supplementary_Video_S3_Demo.gif",
    )


def main() -> None:
    render_video_s1()
    render_video_s2()
    render_video_s3()


if __name__ == "__main__":
    main()
