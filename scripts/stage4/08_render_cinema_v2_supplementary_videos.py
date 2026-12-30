# /// script
# requires-python = ">=3.10, <3.13"
# dependencies = [
#   "pymol-open-source-whl",
#   "rdkit>=2024.3.5",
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
OSCC-SpliceKinome | Cinema-Grade v2 1080p HD Supplementary Video Renderer (Videos S1, S2, S3)
Preserves all v1 videos untouched and renders publication-grade v2 Full-HD (1920x1080 @ 24 fps)
MP4 animations + high-fidelity dithered 960x540 GIF demos + PyMOL (.pse) inspectable sessions:

  - Supplementary_Video_S1_v2_PyMOL3D_ExonSkipping_Allostery_and_37C_MD.mp4
  - Supplementary_Video_S2_v2_Spatial_Visium_InvasiveFront_Tomography.mp4
  - Supplementary_Video_S3_v2_PyMOL3D_Pocket_Selectivity_and_EGFR_Escape.mp4
"""

from __future__ import annotations

import argparse
import io
import shutil
import time
from pathlib import Path

import os
import pymol
pymol.pymol_argv = ["pymol", "-cq"]
pymol.finish_launching()
from pymol import cmd, util

import imageio.v2 as iio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Draw import rdMolDraw2D
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
S3_DIR = ROOT / "results" / "stage3_af3_distal_md"
S4_DIR = ROOT / "results" / "stage4_blind_validation"
VID_DIR = ROOT / "supplementary_videos"
PSE_DIR = VID_DIR / "pymol_sessions"
WORK_DIR = VID_DIR / "v2_work"
ART_DIR = Path(r"C:\Users\Windows\.gemini\antigravity\brain\ad70bbec-92ac-4bf6-b8cd-f424b236f1e3")

VID_DIR.mkdir(parents=True, exist_ok=True)
PSE_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Segoe UI", "Arial", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# Studio Palette
CANVAS_BG = (241, 245, 249)      # #F1F5F9 Architectural porcelain
MASTHEAD_BG = (15, 23, 42)       # #0F172A Deep midnight navy
CARD_BG = (255, 255, 255)        # #FFFFFF Studio card
CARD_BORDER = (203, 213, 225)    # #CBD5E1 Crisp slate border
WELL_BG = (248, 250, 252)        # #F8FAFC Subtle footer/header well
TEXT_NAVY = (15, 23, 42)         # #0F172A Primary dark text
TEXT_SLATE = (71, 85, 105)       # #475569 Secondary text
TEXT_MUTED = (100, 116, 139)     # #64748B Muted caption


def load_font(size: int, bold: bool = False, semibold: bool = False) -> ImageFont.FreeTypeFont:
    win_fonts = Path(r"C:\Windows\Fonts")
    candidates = (
        ["segoeuib.ttf", "arialbd.ttf", "calibrib.ttf"]
        if bold
        else (["seguisb.ttf", "segoeuib.ttf", "arialbd.ttf"] if semibold else ["segoeui.ttf", "arial.ttf", "calibri.ttf"])
    )
    for fn in candidates:
        fp = win_fonts / fn
        if fp.exists():
            return ImageFont.truetype(str(fp), size=size)
    return ImageFont.load_default()


FONT_TITLE = load_font(23, bold=True)
FONT_BADGE = load_font(14, bold=True)
FONT_STATUS = load_font(15, semibold=True)
FONT_CARD_H = load_font(18, bold=True)
FONT_CARD_SUB = load_font(13, semibold=True)
FONT_KPI = load_font(13, bold=True)
FONT_LEG = load_font(13, semibold=True)
FONT_SMALL = load_font(12, semibold=False)


def create_base_canvas(
    title: str,
    file_badge: str,
    chapter_text: str,
    progress: float,
    accent_rgb: tuple[int, int, int] = (14, 165, 233),
) -> Image.Image:
    """Builds the 1920x1080 porcelain studio canvas with midnight masthead & animated chapter bar."""
    img = Image.new("RGB", (1920, 1080), CANVAS_BG)
    draw = ImageDraw.Draw(img)

    # Top Masthead (0..82)
    draw.rectangle([0, 0, 1920, 82], fill=MASTHEAD_BG)
    # Multi-tone accent bar (82..86)
    draw.rectangle([0, 82, 640, 86], fill=(2, 132, 199))
    draw.rectangle([640, 82, 1280, 86], fill=(16, 185, 129))
    draw.rectangle([1280, 82, 1920, 86], fill=(245, 158, 11))

    draw.text((32, 25), title, fill=(248, 250, 252), font=FONT_TITLE)

    # Right journal pill badge
    bw = int(draw.textlength(file_badge, font=FONT_BADGE)) + 32
    bx0 = 1920 - 32 - bw
    draw.rounded_rectangle([bx0, 22, 1920 - 32, 60], radius=19, fill=(30, 41, 59), outline=(71, 85, 105), width=1)
    draw.text((bx0 + 16, 31), file_badge, fill=(125, 211, 252), font=FONT_BADGE)

    # Sub-masthead status & progress bar (y: 96..130)
    draw.rounded_rectangle([28, 96, 1892, 130], radius=10, fill=(255, 255, 255), outline=CARD_BORDER, width=1)
    # Progress track on right side of status bar
    track_x0, track_x1 = 1520, 1874
    draw.rounded_rectangle([track_x0, 108, track_x1, 118], radius=5, fill=(226, 232, 240))
    fill_w = max(12, int(round((track_x1 - track_x0) * np.clip(progress, 0.0, 1.0))))
    draw.rounded_rectangle([track_x0, 108, track_x0 + fill_w, 118], radius=5, fill=accent_rgb)
    draw.ellipse([track_x0 - 16, 107, track_x0 - 4, 119], fill=accent_rgb)
    draw.text((46, 103), chapter_text, fill=TEXT_NAVY, font=FONT_STATUS)

    return img


def draw_studio_card(
    canvas: Image.Image,
    box: tuple[int, int, int, int],
    header: str,
    subtitle: str = "",
    top_stripe: tuple[int, int, int] = (37, 99, 235),
) -> None:
    """Draws an elevated white studio card with soft drop-shadow, top accent stripe, and header band."""
    x0, y0, x1, y1 = box
    # Soft drop shadow
    sh = Image.new("RGBA", (x1 - x0 + 24, y1 - y0 + 24), (0, 0, 0, 0))
    sh_d = ImageDraw.Draw(sh)
    sh_d.rounded_rectangle([12, 14, x1 - x0 + 12, y1 - y0 + 14], radius=16, fill=(15, 23, 42, 22))
    sh = sh.filter(ImageFilter.GaussianBlur(radius=6))
    canvas.paste(sh.convert("RGB"), (x0 - 12, y0 - 10), sh.split()[3])

    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle([x0, y0, x1, y1], radius=16, fill=CARD_BG, outline=CARD_BORDER, width=1)
    # Header subtle tint band
    hdr_h = 56 if subtitle else 44
    draw.rounded_rectangle([x0 + 1, y0 + 1, x1 - 1, y0 + hdr_h], radius=15, fill=WELL_BG)
    draw.rectangle([x0 + 1, y0 + hdr_h - 14, x1 - 1, y0 + hdr_h], fill=WELL_BG)
    draw.line([(x0 + 1, y0 + hdr_h), (x1 - 1, y0 + hdr_h)], fill=(226, 232, 240), width=1)
    # Left colored pill accent inside header
    draw.rounded_rectangle([x0 + 14, y0 + 12, x0 + 20, y0 + hdr_h - 12], radius=3, fill=top_stripe)
    draw.text((x0 + 30, y0 + 9), header, fill=TEXT_NAVY, font=FONT_CARD_H)
    if subtitle:
        draw.text((x0 + 30, y0 + 33), subtitle, fill=TEXT_SLATE, font=FONT_CARD_SUB)


def draw_kpi_pill(
    canvas: Image.Image,
    x: int,
    y: int,
    w: int,
    lines: list[str],
    bg_rgb: tuple[int, int, int],
    border_rgb: tuple[int, int, int],
    text_rgb: tuple[int, int, int] = TEXT_NAVY,
) -> int:
    draw = ImageDraw.Draw(canvas)
    h = 14 + 19 * len(lines)
    draw.rounded_rectangle([x, y, x + w, y + h], radius=10, fill=bg_rgb, outline=border_rgb, width=1)
    for i, ln in enumerate(lines):
        draw.text((x + 14, y + 7 + i * 19), ln, fill=text_rgb, font=FONT_KPI)
    return y + h


def draw_legend_footer(
    canvas: Image.Image,
    box: tuple[int, int, int, int],
    items: list[tuple[tuple[int, int, int], str, str]],
) -> None:
    """Draws a crisp 2-column swatch legend inside a card footer well. kind in {'box','circle','dash'}."""
    x0, y0, x1, y1 = box
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle([x0, y0, x1, y1], radius=10, fill=WELL_BG, outline=(226, 232, 240), width=1)
    col_w = (x1 - x0 - 24) // 2
    for idx, (col, label, kind) in enumerate(items):
        r = idx // 2
        c = idx % 2
        ix = x0 + 14 + c * col_w
        iy = y0 + 10 + r * 24
        if kind == "circle":
            draw.ellipse([ix, iy + 3, ix + 12, iy + 15], fill=col, outline=(30, 41, 59), width=1)
        elif kind == "dash":
            draw.line([(ix, iy + 9), (ix + 5, iy + 9)], fill=col, width=3)
            draw.line([(ix + 8, iy + 9), (ix + 14, iy + 9)], fill=col, width=3)
        else:
            draw.rounded_rectangle([ix, iy + 3, ix + 14, iy + 15], radius=3, fill=col)
        draw.text((ix + 20, iy), label, fill=TEXT_NAVY, font=FONT_LEG)


def fig_to_pil(fig: plt.Figure) -> Image.Image:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(buf[:, :, :3].copy())


def render_rdkit_badge(smiles: str, width: int = 230, height: int = 128) -> Image.Image:
    """Renders crisp ACS-like 2D molecular structure PNG via RDKit MolDraw2DCairo."""
    mol = Chem.MolFromSmiles(smiles)
    AllChem.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DCairo(width * 2, height * 2)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 2.4
    opts.padding = 0.06
    opts.clearBackground = True
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    png_bytes = drawer.GetDrawingText()
    im = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    return im.resize((width, height), Image.Resampling.LANCZOS)


def save_mp4_and_gif(frames: list[np.ndarray], mp4_path: Path, gif_path: Path, fps: int = 24) -> None:
    with iio.get_writer(
        str(mp4_path),
        fps=fps,
        codec="libx264",
        quality=9,
        pixelformat="yuv420p",
        macro_block_size=1,
    ) as writer:
        for fr in frames:
            writer.append_data(fr)

    # High-fidelity 256-color adaptive palette GIF demo (960x540 @ 12 fps)
    pil_frames = []
    base_pal = None
    for idx, fr in enumerate(frames[::2]):
        im_small = Image.fromarray(fr).resize((960, 540), Image.Resampling.LANCZOS)
        if idx == 0:
            base_pal = im_small.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.FLOYDSTEINBERG)
            pil_frames.append(base_pal)
        else:
            q = im_small.quantize(palette=base_pal, dither=Image.Dither.FLOYDSTEINBERG)
            pil_frames.append(q)

    pil_frames[0].save(
        str(gif_path),
        save_all=True,
        append_images=pil_frames[1:],
        duration=int(round(1000 / (fps / 2))),
        loop=0,
        optimize=True,
    )
    shutil.copy2(gif_path, ART_DIR / gif_path.name)
    print(f"[SAVED v2] {mp4_path.name} ({mp4_path.stat().st_size / 1e6:.2f} MB) | {gif_path.name} ({gif_path.stat().st_size / 1e6:.2f} MB)")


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


# ==============================================================================
# VIDEO S1 v2: PyMOL 3D Exon-Skipping Allostery + 37.0 C OpenMM MD
# ==============================================================================
def render_video_s1_v2(n_frames: int = 120, preview_only: bool = False) -> None:
    t_start = time.time()
    cif_wt = S3_DIR / "colab01_boltz2_return" / "models" / "C1A_PRKCI_NUMBL_WT_ATP_model_0.cif"
    cif_b1 = (
        S3_DIR / "af3_server_20jobs" / "unpacked" / "C1B1_PRKCI_NUMBL_dEx9_Splice_ATP"
        / "fold_c1b1_prkci_numbl_dex9_splice_atp_model_0.cif"
    )
    ts_dir = S3_DIR / "colab02_openmm_37C_md_return" / "timeseries"
    ts_wt = pd.read_csv(ts_dir / "C1A_PRKCI_NUMBL_WT_ATP_37C_timeseries.csv")
    ts_sp = pd.read_csv(ts_dir / "C1B1_PRKCI_NUMBL_dEx9_Splice_ATP_37C_timeseries.csv")
    ts_nl = pd.read_csv(ts_dir / "C1C_PRKCI_NUMBL_S324A_Null_ATP_37C_timeseries.csv")

    # Setup PyMOL dual scene aligned on rigid PRKCI catalytic domain (0.44 A RMSD)
    cmd.reinitialize()
    apply_pymol_studio()
    cmd.load(str(cif_wt), "wt")
    cmd.load(str(cif_b1), "b1")
    if cmd.count_atoms("wt") == 0 or cmd.count_atoms("b1") == 0:
        raise RuntimeError("Failed to load S1 CIF structures into PyMOL.")

    cmd.align("b1 and chain A and resi 250-525", "wt and chain A and resi 250-525")

    cmd.set_color("kin_blue", [0.16, 0.35, 0.68])
    cmd.set_color("kin_glass", [0.80, 0.87, 0.97])
    cmd.set_color("pb1_cyan", [0.00, 0.64, 0.78])
    cmd.set_color("pb1_glass", [0.70, 0.92, 0.97])
    cmd.set_color("wt_slate", [0.40, 0.48, 0.60])
    cmd.set_color("ex9_rose", [0.88, 0.11, 0.36])
    cmd.set_color("dex9_green", [0.04, 0.60, 0.42])
    cmd.set_color("atp_gold", [0.96, 0.67, 0.08])
    cmd.set_color("asp_red", [0.85, 0.14, 0.18])
    cmd.set_color("ser_amber", [1.00, 0.45, 0.00])

    cmd.hide("everything", "all")

    # --- Configure State A (WT NUMBL Exon 9+) ---
    cmd.show("cartoon", "wt and chain A and (resi 25-108 or resi 245-560)")
    cmd.color("kin_blue", "wt and chain A")
    cmd.color("pb1_cyan", "wt and chain A and resi 25-108")
    # Surface ONLY on folded PB1 (25-108) and folded kinase domain (245-555)
    cmd.set("surface_color", "kin_glass", "wt and chain A")
    cmd.set("surface_color", "pb1_glass", "wt and chain A and resi 25-108")
    cmd.show("surface", "wt and chain A and (resi 25-108 or resi 245-555)")
    cmd.set("transparency", 0.58, "wt and chain A")

    # WT NUMBL folded PTB + catalytic region + Exon 9 gatekeeper (aa 347-387)
    cmd.show("cartoon", "wt and chain B and resi 68-460")
    cmd.color("wt_slate", "wt and chain B")
    cmd.set("cartoon_transparency", 0.52, "wt and chain B and resi 230-318")
    cmd.set("cartoon_transparency", 0.52, "wt and chain B and resi 388-460")
    cmd.color("ex9_rose", "wt and chain B and resi 347-387")
    cmd.set("surface_color", "ex9_rose", "wt and chain B")
    cmd.show("surface", "wt and chain B and resi 347-387")
    cmd.set("transparency", 0.34, "wt and chain B and resi 347-387")

    wt_atp = "wt and (hetatm or chain L or chain M or chain N)"
    cmd.show("spheres", wt_atp)
    cmd.set("sphere_scale", 0.50, wt_atp)
    cmd.color("atp_gold", wt_atp)

    cmd.show("sticks", "wt and chain A and resi 378")
    cmd.set("stick_radius", 0.28, "wt and chain A and resi 378")
    cmd.color("asp_red", "wt and chain A and resi 378")

    cmd.show("spheres", "wt and chain B and resi 324")
    cmd.set("sphere_scale", 0.76, "wt and chain B and resi 324")
    cmd.color("ser_amber", "wt and chain B and resi 324")

    cmd.distance("d_wt", "wt and chain A and resi 378 and name CA", "wt and chain B and resi 324 and name CA")
    cmd.hide("labels", "d_wt")
    cmd.set("dash_color", "ex9_rose", "d_wt")
    cmd.set("dash_radius", 0.18, "d_wt")
    cmd.set("dash_gap", 0.38, "d_wt")

    # --- Configure State B1 (OSCC NUMBL dEx9 Attack State) ---
    cmd.show("cartoon", "b1 and chain A and (resi 25-108 or resi 245-560)")
    cmd.color("kin_blue", "b1 and chain A")
    cmd.color("pb1_cyan", "b1 and chain A and resi 25-108")
    cmd.set("surface_color", "kin_glass", "b1 and chain A")
    cmd.set("surface_color", "pb1_glass", "b1 and chain A and resi 25-108")
    cmd.show("surface", "b1 and chain A and (resi 25-108 or resi 245-555)")
    cmd.set("transparency", 0.58, "b1 and chain A")

    # Folded NUMBL PTB domain (72-235) docked on PB1 + catalytic Ser324 loop (308-348) inside active cleft
    cmd.show("cartoon", "b1 and chain B and (resi 70-235 or resi 305-352)")
    cmd.color("dex9_green", "b1 and chain B")

    cmd.show("spheres", "b1 and hetatm")
    cmd.set("sphere_scale", 0.50, "b1 and hetatm")
    cmd.color("atp_gold", "b1 and hetatm")

    cmd.show("sticks", "b1 and chain A and resi 378")
    cmd.set("stick_radius", 0.28, "b1 and chain A and resi 378")
    cmd.color("asp_red", "b1 and chain A and resi 378")

    cmd.show("spheres", "b1 and chain B and resi 324")
    cmd.set("sphere_scale", 0.78, "b1 and chain B and resi 324")
    cmd.color("ser_amber", "b1 and chain B and resi 324")

    cmd.distance("d_b1", "b1 and chain A and resi 378 and name OD1", "b1 and chain B and resi 324 and name OG")
    cmd.hide("labels", "d_b1")
    cmd.set("dash_color", "asp_red", "d_b1")
    cmd.set("dash_radius", 0.16, "d_b1")
    cmd.set("dash_gap", 0.22, "d_b1")

    # Establish clean camera views for each state centered on PRKCI + NUMBL core, plus save .pse sessions
    cmd.enable("wt"); cmd.enable("d_wt"); cmd.disable("b1"); cmd.disable("d_b1")
    cmd.orient("wt and ((chain A and resi 25-555) or (chain B and resi 75-387))")
    cmd.zoom("wt and ((chain A and resi 25-555) or (chain B and resi 75-387))", buffer=3.0)
    base_view_wt = cmd.get_view()
    cmd.save(str(PSE_DIR / "VideoS1_StateA_WT_NUMBL.pse"))

    cmd.disable("wt"); cmd.disable("d_wt"); cmd.enable("b1"); cmd.enable("d_b1")
    cmd.orient("b1 and ((chain A and resi 25-555) or (chain B and (resi 75-230 or resi 315-345)))")
    cmd.zoom("b1 and ((chain A and resi 25-555) or (chain B and (resi 75-230 or resi 315-345)))", buffer=3.5)
    base_view_b1 = cmd.get_view()
    cmd.save(str(PSE_DIR / "VideoS1_StateB1_OSCC_NUMBL_dEx9.pse"))

    frame_indices = [52] if preview_only else list(range(n_frames))
    frames_out: list[np.ndarray] = []

    rmsd_ymax = max(36.0, float(ts_nl["rmsd_A"].max()) * 1.12)

    for fi in frame_indices:
        prog = fi / max(1, (n_frames - 1))
        deg = 360.0 * (fi / n_frames)
        md_idx = min(len(ts_wt) - 1, int(round(prog * (len(ts_wt) - 1))))
        cur_t = float(ts_wt["time_ns"].iloc[md_idx])

        # Ray-trace State A (WT)
        wt_png = WORK_DIR / "tmp_s1_wt.png"
        b1_png = WORK_DIR / "tmp_s1_b1.png"

        cmd.disable("b1"); cmd.disable("d_b1"); cmd.enable("wt"); cmd.enable("d_wt")
        cmd.set_view(base_view_wt)
        cmd.turn("y", deg)
        cmd.ray(548, 600)
        cmd.png(str(wt_png))

        # Ray-trace State B1 (dEx9)
        cmd.disable("wt"); cmd.disable("d_wt"); cmd.enable("b1"); cmd.enable("d_b1")
        cmd.set_view(base_view_b1)
        cmd.turn("y", deg)
        cmd.ray(548, 600)
        cmd.png(str(b1_png))

        chapter = (
            f"360° All-Atom Structural Orbit ({int(round(deg)):3d}°) & Synchronized 37.0 °C Explicit-Solvent MD (t = {cur_t:4.1f} / 25.0 ns)  —  "
            + (
                "Exon 9 Gatekeeper Blocks Wild-Type NUMBL Approach (63.8 Å)"
                if prog < 0.34
                else (
                    "Exon-9 Skipping Unlocks >15 Å PB1 Docking (353 Heavy-Atom Contacts)"
                    if prog < 0.68
                    else "Sub-3 Å Ser324 Phosphoryl-Transfer Lock vs. 8.7× S324A Thermal Unanchoring"
                )
            )
        )

        canvas = create_base_canvas(
            "Exon-Skipping Allostery Unlocks >15 Å PRKCI–NUMBL Distal Docking & 37.0 °C Catalytic Lock-In",
            "Genome Medicine | Additional file 2: Video S1",
            chapter,
            prog,
            accent_rgb=(5, 150, 105),
        )

        # Card 1: State A WT
        draw_studio_card(
            canvas, (28, 144, 604, 1050),
            "State A: Wild-Type NUMBL (Exon 9+)",
            "Homeostatic mucosa — Cassette Exon 9 sterically blocks cleft",
            top_stripe=(225, 29, 72),
        )
        draw_kpi_pill(
            canvas, 44, 210, 544,
            [
                "Boltz-2 ipTM = 0.360   |   Proximal Contacts (<=4.5 Å) = 0",
                "Ser324 -> Asp378 = 63.78 Å  (Sterically Gated in 37.0 °C Water)",
            ],
            bg_rgb=(255, 241, 242), border_rgb=(251, 113, 133),
        )
        im_wt = Image.open(wt_png).convert("RGB")
        canvas.paste(im_wt, (42, 272))
        draw_legend_footer(
            canvas, (44, 956, 588, 1036),
            [
                ((41, 89, 173), "3q26 PRKCI Kinase", "box"),
                ((0, 163, 199), "PB1 Dock (aa 25–108)", "box"),
                ((224, 28, 92), "Exon 9 Gatekeeper (347–387)", "box"),
                ((102, 122, 153), "WT NUMBL (609 aa)", "box"),
                ((245, 171, 20), "ATP + 2 Mg2+ Cofactor", "circle"),
                ((255, 115, 0), "Orphan Ser324 (63.8 Å)", "circle"),
            ],
        )

        # Card 2: State B1 OSCC dEx9
        draw_studio_card(
            canvas, (622, 144, 1198, 1050),
            "State B1: OSCC Tumor NUMBL ΔEx9 + ATP",
            "Leading-edge exon skipping unlocks PB1 dock & sub-3 Å attack",
            top_stripe=(5, 150, 105),
        )
        draw_kpi_pill(
            canvas, 638, 210, 544,
            [
                "Boltz-2 ipTM = 0.570 (+0.210)  |  PB1 Distal Contacts = 353 (+72%)",
                "AF3 Attack State: 2.45 Å to Asp378  /  2.94 Å to ATP γ-Phosphate",
            ],
            bg_rgb=(236, 253, 245), border_rgb=(52, 211, 153),
        )
        im_b1 = Image.open(b1_png).convert("RGB")
        canvas.paste(im_b1, (636, 272))
        draw_legend_footer(
            canvas, (638, 956, 1182, 1036),
            [
                ((41, 89, 173), "3q26 PRKCI Catalytic Core", "box"),
                ((0, 163, 199), "PB1 >15 Å Anchor (353 Contacts)", "box"),
                ((10, 153, 107), "OSCC NUMBL ΔEx9 (568 aa)", "box"),
                ((217, 36, 46), "Catalytic Base Asp378", "dash"),
                ((245, 171, 20), "ATP + 2 Mg2+ Cofactor", "circle"),
                ((255, 115, 0), "Ser324 (-41.3 Å Pull-In!)", "circle"),
            ],
        )

        # Right Column: 2 Stacked High-DPI Matplotlib Studio Cards
        draw_studio_card(
            canvas, (1216, 144, 1892, 586),
            f"37.0 °C Explicit-Solvent MD: Catalytic Cleft Capture (t = {cur_t:4.1f} ns)",
            "OpenMM 8  |  CHARMM36m + TIP3P Water  |  0.15 M NaCl  |  310.15 K",
            top_stripe=(2, 132, 199),
        )
        draw_studio_card(
            canvas, (1216, 604, 1892, 1050),
            "Single-Atom S324A Control: Polar Tethering vs. Thermal Unanchoring",
            "Mutating Ser324 -> Ala abolishes polar lock (8.7× RMSF jump: 2.68 -> 23.28 Å)",
            top_stripe=(217, 119, 6),
        )

        # Plot Top-Right MD Distance
        fig1, ax1 = plt.subplots(figsize=(6.45, 3.55), dpi=100, facecolor="white")
        ax1.set_facecolor("#FFFFFF")
        ax1.axhspan(0, 28.0, color="#ECFDF5", alpha=0.95, zorder=0)
        ax1.axhline(28.0, color="#10B981", linestyle=":", lw=1.1, zorder=1)
        ax1.text(0.4, 8.5, "Productive Catalytic Capture Zone (< 28 Å)", color="#047857", fontsize=8.8, fontweight="bold")

        ax1.plot(ts_wt["time_ns"], ts_wt["d_catalytic_A"], color="#94A3B8", lw=1.2, alpha=0.32)
        ax1.plot(ts_sp["time_ns"], ts_sp["d_catalytic_A"], color="#6EE7B7", lw=1.2, alpha=0.38)

        ax1.plot(
            ts_wt["time_ns"].iloc[: md_idx + 1], ts_wt["d_catalytic_A"].iloc[: md_idx + 1],
            color="#3B82F6", lw=2.3, label=f"WT Exon 9+ ({ts_wt['d_catalytic_A'].iloc[md_idx]:.1f} Å, Excluded)",
        )
        ax1.plot(
            ts_sp["time_ns"].iloc[: md_idx + 1], ts_sp["d_catalytic_A"].iloc[: md_idx + 1],
            color="#059669", lw=2.6, label=f"OSCC NUMBL ΔEx9 ({ts_sp['d_catalytic_A'].iloc[md_idx]:.1f} Å, Locked)",
        )
        ax1.scatter([cur_t], [ts_wt["d_catalytic_A"].iloc[md_idx]], c="#3B82F6", s=52, edgecolors="white", linewidths=1.2, zorder=6)
        ax1.scatter([cur_t], [ts_sp["d_catalytic_A"].iloc[md_idx]], c="#059669", s=62, edgecolors="white", linewidths=1.2, zorder=6)
        ax1.axvline(cur_t, color="#F59E0B", linestyle="--", lw=1.3, alpha=0.85)

        ax1.set_xlim(0, 25.0)
        ax1.set_ylim(0, 76.0)
        ax1.set_xlabel("Simulation Time at 37.0 °C (ns)", fontsize=9.5, color="#334155", fontweight="bold")
        ax1.set_ylabel("Ser324 to Asp378 (Å)", fontsize=9.8, color="#0F172A", fontweight="bold")
        ax1.grid(True, color="#E2E8F0", linestyle="-", lw=0.7)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        ax1.spines["left"].set_color("#94A3B8")
        ax1.spines["bottom"].set_color("#94A3B8")
        ax1.tick_params(colors="#475569", labelsize=8.8)
        ax1.legend(loc="upper right", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.6)
        fig1.tight_layout(pad=0.7)
        canvas.paste(fig_to_pil(fig1), (1230, 212))
        plt.close(fig1)

        # Plot Bottom-Right MD RMSD (Full unclipped range + clean RMSF comparison)
        fig2, ax2 = plt.subplots(figsize=(6.45, 3.60), dpi=100, facecolor="white")
        ax2.set_facecolor("#FFFFFF")
        ax2.plot(ts_nl["time_ns"], ts_nl["rmsd_A"], color="#FECDD3", lw=1.1, alpha=0.55)
        ax2.plot(ts_wt["time_ns"], ts_wt["rmsd_A"], color="#BFDBFE", lw=1.1, alpha=0.45)
        ax2.plot(ts_sp["time_ns"], ts_sp["rmsd_A"], color="#A7F3D0", lw=1.1, alpha=0.45)

        ax2.plot(
            ts_nl["time_ns"].iloc[: md_idx + 1], ts_nl["rmsd_A"].iloc[: md_idx + 1],
            color="#E11D48", lw=1.9, linestyle="-", alpha=0.90,
            label="S324A Null Control (RMSF = 23.28 Å, 8.7× Unanchored)",
        )
        ax2.plot(
            ts_wt["time_ns"].iloc[: md_idx + 1], ts_wt["rmsd_A"].iloc[: md_idx + 1],
            color="#2563EB", lw=2.0, label="WT NUMBL Exon 9+ (RMSF = 3.04 Å)",
        )
        ax2.plot(
            ts_sp["time_ns"].iloc[: md_idx + 1], ts_sp["rmsd_A"].iloc[: md_idx + 1],
            color="#059669", lw=2.5, label="OSCC NUMBL ΔEx9 (RMSF = 2.68 Å, Rigid Lock)",
        )
        ax2.scatter([cur_t], [ts_nl["rmsd_A"].iloc[md_idx]], c="#E11D48", s=46, edgecolors="white", linewidths=1.0, zorder=6)
        ax2.scatter([cur_t], [ts_sp["rmsd_A"].iloc[md_idx]], c="#059669", s=58, edgecolors="white", linewidths=1.2, zorder=7)
        ax2.axvline(cur_t, color="#F59E0B", linestyle="--", lw=1.3, alpha=0.85)

        ax2.set_xlim(0, 25.0)
        ax2.set_ylim(0, rmsd_ymax)
        ax2.set_xlabel("Explicit-Solvent Simulation Time at 37.0 °C / 310.15 K (ns)", fontsize=9.5, color="#334155", fontweight="bold")
        ax2.set_ylabel("Backbone Cα RMSD (Å)", fontsize=9.8, color="#0F172A", fontweight="bold")
        ax2.grid(True, color="#E2E8F0", linestyle="-", lw=0.7)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        ax2.spines["left"].set_color("#94A3B8")
        ax2.spines["bottom"].set_color("#94A3B8")
        ax2.tick_params(colors="#475569", labelsize=8.8)
        ax2.legend(loc="upper left", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.3)
        fig2.tight_layout(pad=0.7)
        canvas.paste(fig_to_pil(fig2), (1230, 672))
        plt.close(fig2)

        if preview_only:
            out_prev = WORK_DIR / "composite_preview_S1_v2.png"
            canvas.save(out_prev)
            print(f"[PREVIEW S1 v2] Saved {out_prev} in {time.time() - t_start:.1f}s")
            return

        frames_out.append(np.asarray(canvas))

    save_mp4_and_gif(
        frames_out,
        VID_DIR / "Supplementary_Video_S1_v2_PyMOL3D_ExonSkipping_Allostery_and_37C_MD.mp4",
        VID_DIR / "Supplementary_Video_S1_v2_Demo.gif",
    )


# ==============================================================================
# VIDEO S2 v2: High-Contrast Equal-Aspect 10x Visium Spatial Tomography
# ==============================================================================
def render_video_s2_v2(n_frames: int = 144, preview_only: bool = False) -> None:
    t_start = time.time()
    sp_df = pd.read_csv(S4_DIR / "03_gse208253_visium_blind_spatial_spots.csv")
    sec_sum = pd.read_csv(S4_DIR / "03_gse208253_visium_per_section_summary.csv").set_index("gsm_id")

    sections_meta = [
        ("GSM6339631", "Section s1 (GSM6339631)", "1,144 spots  |  LE > Core p = 1.4e-23  |  Halo ρ = +0.49"),
        ("GSM6339632", "Section s2 (GSM6339632)", "1,764 spots  |  LE > Core p = 1.8e-19  |  Halo ρ = +0.22"),
        ("GSM6339633", "Section s3 (GSM6339633)", "962 spots    |  LE > Core p = 9.8e-14  |  Halo ρ = +0.36"),
        ("GSM6339634", "Section s4 (GSM6339634)", "1,932 spots  |  LE > Core p = 2.8e-26  |  Halo ρ = +0.32"),
    ]

    # Precompute continuous equal-aspect 2D Gaussian tissue silhouette & radial depth fields per section
    precomp = {}
    sp_df["wave_pct"] = 0.0
    for gsm, _, _ in sections_meta:
        sub = sp_df[sp_df["gsm_id"] == gsm].copy()
        x = sub["pxl_x"].to_numpy(dtype=float)
        y = -sub["pxl_y"].to_numpy(dtype=float)
        q = sub["leading_edge_vs_core_score"].rank(pct=True).to_numpy()
        sub["wave_pct"] = q
        sp_df.loc[sub.index, "wave_pct"] = q

        # Estimate Visium inter-spot pitch via nearest neighbor
        tree = cKDTree(np.column_stack([x, y]))
        dists, _ = tree.query(np.column_stack([x, y]), k=2)
        pitch = float(np.median(dists[:, 1]))

        pad = pitch * 2.4
        xmin, xmax = x.min() - pad, x.max() + pad
        ymin, ymax = y.min() - pad, y.max() + pad

        # Match target dark-field viewport aspect ratio (560 x 326 -> ratio 1.718) without distorting tissue!
        target_ratio = 556.0 / 318.0
        w_data = xmax - xmin
        h_data = ymax - ymin
        if (w_data / h_data) < target_ratio:
            new_w = h_data * target_ratio
            cx = 0.5 * (xmin + xmax)
            xmin, xmax = cx - 0.5 * new_w, cx + 0.5 * new_w
        else:
            new_h = w_data / target_ratio
            cy = 0.5 * (ymin + ymax)
            ymin, ymax = cy - 0.5 * new_h, cy + 0.5 * new_h

        gx = np.linspace(xmin, xmax, 220)
        gy = np.linspace(ymin, ymax, 126)
        GX, GY = np.meshgrid(gx, gy)
        grid_pts = np.column_stack([GX.ravel(), GY.ravel()])
        gd, gidx = tree.query(grid_pts, k=1)
        tissue_mask = (gd.reshape(GX.shape) <= pitch * 1.45)

        val_grid = sub["frozen_noncircular_rewire_z"].to_numpy()[gidx].reshape(GX.shape)
        val_smooth = gaussian_filter(val_grid, sigma=1.6)
        val_masked = np.ma.masked_where(~tissue_mask, val_smooth)

        precomp[gsm] = {
            "sub": sub,
            "x": x,
            "y": y,
            "xmin": xmin,
            "xmax": xmax,
            "ymin": ymin,
            "ymax": ymax,
            "GX": GX,
            "GY": GY,
            "tissue_mask": tissue_mask.astype(float),
            "val_masked": val_masked,
            "spot_s": float(np.clip((265.0 / np.sqrt(len(sub))) ** 2 * 1.85, 16.0, 42.0)),
        }

    # Precompute 20-bin radial depth curve across all 5,802 pooled spots
    sp_df["depth_bin"] = pd.qcut(sp_df["wave_pct"], q=20, labels=False)
    grp = sp_df.groupby("depth_bin").agg(
        depth_pct=("wave_pct", "mean"),
        rewire_mean=("frozen_noncircular_rewire_z", "mean"),
        rewire_se=("frozen_noncircular_rewire_z", lambda s: s.std() / np.sqrt(len(s))),
        halo_mean=("neighbor_osteolytic_neurotropic_halo_z", "mean"),
        halo_se=("neighbor_osteolytic_neurotropic_halo_z", lambda s: s.std() / np.sqrt(len(s))),
    ).reset_index()

    # Custom high-contrast dark-field perceptual colormap (Deep Sapphire -> Slate -> Coral -> Gold)
    spatial_cmap = LinearSegmentedColormap.from_list(
        "oscc_spatial",
        ["#1D4ED8", "#3B82F6", "#475569", "#F43F5E", "#FB923C", "#FDE047"],
        N=256,
    )

    card_boxes = [
        (28, 144, 616, 586),
        (632, 144, 1220, 586),
        (28, 604, 616, 1050),
        (632, 604, 1220, 1050),
    ]

    frame_indices = [108] if preview_only else list(range(n_frames))
    frames_out: list[np.ndarray] = []

    for fi in frame_indices:
        prog = min(1.0, fi / (n_frames * 0.80))
        pulse = 0.5 + 0.5 * np.sin(2.0 * np.pi * fi / 20.0)

        chapter = (
            f"Tomographic Wavefront Depth: {int(round(prog * 100)):3d}%  |  "
            + (
                "Phase 1: Keratinizing Tumor Core (>80% Bulk Volume — Low Rewiring Explains TCGA Bulk Dilution)"
                if prog < 0.38
                else (
                    "Phase 2: Traversing Architectural Transition Zone Across 4 Stage IVA Oral Cryosections"
                    if prog < 0.74
                    else "Phase 3: Infiltrating Leading Edge × 6-NN Osteolytic/Neurotropic Stroma Halo (p = 2.00e-150!)"
                )
            )
        )

        canvas = create_base_canvas(
            "In-Situ 10x Visium Spatial Tomography of Frozen Splice-Kinase Rewiring (5,802 Spots; LE > Core p = 5.12e-77)",
            "Genome Medicine | Additional file 3: Video S2",
            chapter,
            fi / max(1, n_frames - 1),
            accent_rgb=(244, 63, 94),
        )

        # Render 4 Equal-Aspect Dark-Field Fluorescence Microscopy Tissue Cards
        for box, (gsm, h_title, h_sub) in zip(card_boxes, sections_meta):
            draw_studio_card(canvas, box, h_title, h_sub, top_stripe=(244, 63, 94))
            pc = precomp[gsm]
            sub = pc["sub"]

            fig_s, ax_s = plt.subplots(figsize=(5.60, 3.56), dpi=100, facecolor="#0B1120")
            ax_s.set_facecolor("#0B1120")
            ax_s.set_position([0.0, 0.0, 1.0, 1.0])

            # Subtle tissue boundary contour + soft ambient density field
            ax_s.contour(
                pc["GX"], pc["GY"], pc["tissue_mask"],
                levels=[0.5], colors=["#334155"], linewidths=1.1, alpha=0.85, zorder=1,
            )
            ax_s.imshow(
                pc["val_masked"],
                extent=[pc["xmin"], pc["xmax"], pc["ymin"], pc["ymax"]],
                origin="lower",
                cmap=spatial_cmap,
                vmin=-1.45,
                vmax=1.65,
                alpha=0.22,
                aspect="equal",
                zorder=2,
            )

            q = sub["wave_pct"].to_numpy()
            active = q <= (prog + 0.02)
            front = (q > (prog - 0.055)) & (q <= (prog + 0.035)) & (prog < 0.99)
            dim = ~active

            if dim.any():
                ax_s.scatter(pc["x"][dim], pc["y"][dim], c="#1E293B", s=pc["spot_s"] * 0.78, alpha=0.75, edgecolors="none", zorder=3)
            if active.any():
                ax_s.scatter(
                    pc["x"][active], pc["y"][active],
                    c=sub["frozen_noncircular_rewire_z"].to_numpy()[active],
                    cmap=spatial_cmap, vmin=-1.45, vmax=1.65,
                    s=pc["spot_s"], alpha=0.96, edgecolors="#0F172A", linewidths=0.25, zorder=4,
                )
            if front.any():
                ax_s.scatter(
                    pc["x"][front], pc["y"][front],
                    facecolors="none", edgecolors="#38BDF8",
                    s=pc["spot_s"] * 1.9, linewidths=1.3, alpha=0.92, zorder=5,
                )
            if prog >= 0.74:
                rim = (
                    (sub["spatial_zone"] == "Leading_Edge_LE")
                    & (sub["neighbor_osteolytic_neurotropic_halo_z"] > 0.42)
                    & (sub["frozen_noncircular_rewire_z"] > 0.32)
                ).to_numpy()
                if rim.any():
                    ax_s.scatter(
                        pc["x"][rim], pc["y"][rim],
                        facecolors="none", edgecolors="#FDE047",
                        s=pc["spot_s"] * (1.85 + 0.55 * pulse), linewidths=1.35, zorder=6,
                    )

            ax_s.set_xlim(pc["xmin"], pc["xmax"])
            ax_s.set_ylim(pc["ymin"], pc["ymax"])
            ax_s.set_aspect("equal")
            ax_s.axis("off")

            im_s = fig_to_pil(fig_s)
            plt.close(fig_s)

            # Paste dark-field well with rounded corners inside studio card
            mask_r = Image.new("L", im_s.size, 0)
            ImageDraw.Draw(mask_r).rounded_rectangle([0, 0, im_s.size[0] - 1, im_s.size[1] - 1], radius=12, fill=255)
            canvas.paste(im_s, (box[0] + 14, box[1] + 68), mask_r)

        # Right Column Top Card: Synchronized Spatial Depth Wavefront Profile
        draw_studio_card(
            canvas, (1236, 144, 1892, 586),
            "Spatial Radial Gradient: Core Dilution vs. Leading-Edge Eruption",
            "Pooled 5,802 Visium spots — frozen CGU weights without recalibration",
            top_stripe=(2, 132, 199),
        )
        fig_g, ax_g = plt.subplots(figsize=(6.25, 3.55), dpi=100, facecolor="white")
        ax_g.set_facecolor("#FFFFFF")
        ax_g.axvspan(0, 65, color="#EFF6FF", alpha=0.80)
        ax_g.axvspan(75, 100, color="#FFF1F2", alpha=0.90)
        ax_g.axhline(0.0, color="#94A3B8", linestyle=":", lw=1.0)
        ax_g.text(4, 0.50, "Keratinizing Core\n(Dilutes Bulk RNA)", color="#1E40AF", fontsize=8.3, fontweight="bold")
        ax_g.text(76.5, 0.50, "Invasive Rim\n(p = 5.1e-77)", color="#BE123C", fontsize=8.3, fontweight="bold")

        gx_pct = grp["depth_pct"].to_numpy() * 100.0
        ax_g.plot(gx_pct, grp["rewire_mean"], color="#CBD5E1", lw=1.4)
        ax_g.plot(gx_pct, grp["halo_mean"], color="#E2E8F0", lw=1.4, linestyle="--")

        vis = grp["depth_pct"] <= (prog + 0.04)
        if vis.sum() >= 2:
            gv = grp.loc[vis]
            vx = gv["depth_pct"].to_numpy() * 100.0
            ax_g.fill_between(
                vx, gv["rewire_mean"] - 1.96 * gv["rewire_se"], gv["rewire_mean"] + 1.96 * gv["rewire_se"],
                color="#F43F5E", alpha=0.18,
            )
            ax_g.plot(vx, gv["rewire_mean"], color="#E11D48", lw=2.6, label="Frozen OSCC Rewire Score (z)")
            ax_g.plot(vx, gv["halo_mean"], color="#D97706", lw=2.2, linestyle="--", label="6-NN Osteolytic / PNI Halo (z)")
            ax_g.scatter([vx[-1]], [gv["rewire_mean"].iloc[-1]], c="#E11D48", s=58, edgecolors="white", zorder=6)

        ax_g.axvline(prog * 100.0, color="#0284C7", linestyle="--", lw=1.3)
        ax_g.set_xlim(0, 100)
        ax_g.set_ylim(-0.55, 0.68)
        ax_g.set_xlabel("Radial Tissue Invasion Depth (% Core -> Infiltrating Margin)", fontsize=9.2, color="#334155", fontweight="bold")
        ax_g.set_ylabel("Standardized Activity (z-score)", fontsize=9.5, color="#0F172A", fontweight="bold")
        ax_g.grid(True, color="#E2E8F0", lw=0.7)
        ax_g.spines["top"].set_visible(False)
        ax_g.spines["right"].set_visible(False)
        ax_g.tick_params(colors="#475569", labelsize=8.6)
        ax_g.legend(loc="lower left", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.3)
        fig_g.tight_layout(pad=0.7)
        canvas.paste(fig_to_pil(fig_g), (1250, 212))
        plt.close(fig_g)

        # Right Column Bottom Card: Per-Section Blind Replication Dumbbell Chart + Colorbar
        draw_studio_card(
            canvas, (1236, 604, 1892, 1050),
            "4/4 Blind Stage IVA Replication & Spatial Color Scale",
            "Paired Tumor Core vs. Infiltrating Leading Edge mean rewire score",
            top_stripe=(217, 119, 6),
        )
        fig_b = plt.figure(figsize=(6.25, 3.60), dpi=100, facecolor="white")
        ax_b = fig_b.add_axes([0.16, 0.34, 0.79, 0.58])
        cax = fig_b.add_axes([0.16, 0.11, 0.79, 0.065])

        ylabs = ["s1 (n=1,144)", "s2 (n=1,764)", "s3 (n=962)", "s4 (n=1,932)"]
        gids = ["GSM6339631", "GSM6339632", "GSM6339633", "GSM6339634"]
        yp = np.arange(4)
        for i, gid in enumerate(gids):
            r = sec_sum.loc[gid]
            sub_sec = precomp[gid]["sub"]
            tc_m = float(sub_sec.loc[sub_sec["spatial_zone"] == "Tumor_Core_TC", "frozen_noncircular_rewire_z"].mean())
            le_m = float(sub_sec.loc[sub_sec["spatial_zone"] == "Leading_Edge_LE", "frozen_noncircular_rewire_z"].mean())
            cur_le = tc_m + (le_m - tc_m) * prog
            ax_b.plot([tc_m, cur_le], [i, i], color="#94A3B8", lw=2.8, zorder=2)
            ax_b.scatter([tc_m], [i], c="#2563EB", s=85, edgecolors="white", linewidths=1.2, zorder=4, label="Tumor Core" if i == 0 else "")
            ax_b.scatter([cur_le], [i], c="#E11D48", s=95, edgecolors="white", linewidths=1.2, zorder=5, label="Leading Edge" if i == 0 else "")
            if prog > 0.72:
                ax_b.text(le_m + 0.03, i, f"Halo ρ = +{float(r['spearman_rewire_vs_neighbor_osteoneuro_stroma']):.2f}", va="center", fontsize=8.4, color="#0F172A", fontweight="bold")

        ax_b.axvline(0.0, color="#CBD5E1", linestyle="--", lw=1.0)
        ax_b.set_yticks(yp)
        ax_b.set_yticklabels(ylabs, fontsize=9.0, fontweight="bold", color="#0F172A")
        ax_b.set_ylim(4.25, -0.55)
        ax_b.set_xlim(-0.50, 0.82)
        ax_b.set_xlabel("Mean Non-Circular Frozen Rewire Score (z)", fontsize=9.0, color="#334155", fontweight="bold")
        ax_b.grid(True, axis="x", color="#E2E8F0", lw=0.7)
        ax_b.spines["top"].set_visible(False)
        ax_b.spines["right"].set_visible(False)
        ax_b.legend(loc="lower left", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.2)

        cb_grad = np.linspace(-1.45, 1.65, 256).reshape(1, -1)
        cax.imshow(cb_grad, aspect="auto", cmap=spatial_cmap, extent=[-1.45, 1.65, 0, 1])
        cax.set_yticks([])
        cax.set_xlabel("Dark-Field Spot Color: Frozen Rewire z  (Gold Ring = Osteolytic/PNI Rim)", fontsize=8.2, color="#475569", fontweight="bold")
        cax.tick_params(labelsize=8.0, colors="#475569")

        canvas.paste(fig_to_pil(fig_b), (1250, 672))
        plt.close(fig_b)

        if preview_only:
            out_prev = WORK_DIR / "composite_preview_S2_v2.png"
            canvas.save(out_prev)
            print(f"[PREVIEW S2 v2] Saved {out_prev} in {time.time() - t_start:.1f}s")
            return

        frames_out.append(np.asarray(canvas))

    save_mp4_and_gif(
        frames_out,
        VID_DIR / "Supplementary_Video_S2_v2_Spatial_Visium_InvasiveFront_Tomography.mp4",
        VID_DIR / "Supplementary_Video_S2_v2_Demo.gif",
    )


# ==============================================================================
# VIDEO S3 v2: PyMOL 3D Pocket Cavities + RDKit 2D Structures + EGFR Escape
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

    # Critical fix: set surface_color on ALL of chain A first so partial pocket surface has zero green boundary artifacts!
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
    cmd.zoom("lig", buffer=8.8)
    v = cmd.get_view()
    cmd.save(str(pse_out))
    return v


def render_video_s3_v2(n_frames: int = 120, preview_only: bool = False) -> None:
    t_start = time.time()
    poses_dir = S4_DIR / "colab04_boltz2_ligand_return" / "poses"
    lg_df = pd.read_csv(S4_DIR / "07_boltz2_kinase_ligand_selectivity_annotated.csv")
    cur_df = pd.read_csv(S4_DIR / "05_stage4_curated_kinase_inhibitors_and_decoys.csv").set_index("compound_name")
    cg_df = pd.read_csv(S4_DIR / "06_cellgemma_e4b_full70token_transcriptomic_reversal.csv").set_index("pert_id")

    rd_silm = render_rdkit_badge(str(cur_df.loc["Silmitasertib", "canonical_smiles"]), width=224, height=118)
    rd_sotr = render_rdkit_badge(str(cur_df.loc["Sotrastaurin", "canonical_smiles"]), width=224, height=118)

    frame_indices = [84] if preview_only else list(range(n_frames))

    # Pre-render smooth harmonic pocket parallax frames for CK2+Silmitasertib and PRKCI+Sotrastaurin
    ck2_frames: dict[int, Image.Image] = {}
    v_ck2 = setup_pocket_scene(
        poses_dir / "L_CSNK2A1_Silmitasertib_ACTIVE_model_0.cif",
        "ck2", [0.05, 0.68, 0.46],
        PSE_DIR / "VideoS3_CSNK2A1_Silmitasertib.pse",
    )
    tmp_p = WORK_DIR / "tmp_s3_pocket.png"
    for fi in frame_indices:
        phase = 2.0 * np.pi * (fi / n_frames)
        yaw = 30.0 * np.sin(phase)
        pitch = 9.0 * np.cos(phase)
        cmd.set_view(v_ck2)
        cmd.turn("y", yaw)
        cmd.turn("x", pitch)
        cmd.ray(534, 520)
        cmd.png(str(tmp_p))
        ck2_frames[fi] = Image.open(tmp_p).convert("RGB").copy()

    prk_frames: dict[int, Image.Image] = {}
    v_prk = setup_pocket_scene(
        poses_dir / "L_PRKCI_Sotrastaurin_ACTIVE_model_0.cif",
        "prkci", [0.95, 0.45, 0.08],
        PSE_DIR / "VideoS3_PRKCI_Sotrastaurin.pse",
    )
    for fi in frame_indices:
        phase = 2.0 * np.pi * (fi / n_frames)
        yaw = 30.0 * np.sin(phase)
        pitch = 9.0 * np.cos(phase)
        cmd.set_view(v_prk)
        cmd.turn("y", yaw)
        cmd.turn("x", pitch)
        cmd.ray(534, 520)
        cmd.png(str(tmp_p))
        prk_frames[fi] = Image.open(tmp_p).convert("RGB").copy()

    kinases = ["PRKCI", "PAK1", "MARK2", "CSNK2A1", "PRKACB"]
    k_map = {k: i for i, k in enumerate(kinases)}

    frames_out: list[np.ndarray] = []
    for fi in frame_indices:
        prog = fi / max(1, n_frames - 1)
        reveal = min(1.0, fi / max(1.0, n_frames * 0.68))

        chapter = (
            "All-Atom ATP-Cleft Cavity Docking & Leading-Edge Perturbation  —  "
            + (
                "Nanomolar Cognate Binding vs. Micromolar EGFR/COX-2 Decoy Rejection (AUROC = 1.000)"
                if prog < 0.50
                else "Resolving Gefitinib +ENG/+HEY2/+STMN2 Escape via Stratified PRKCI Dual Blockade"
            )
        )

        canvas = create_base_canvas(
            "Decoy-Controlled All-Atom Pocket Selectivity (AUROC = 1.000) & Dual-Kinase Reversal of EGFR Escape",
            "Genome Medicine | Additional file 4: Video S3",
            chapter,
            prog,
            accent_rgb=(2, 132, 199),
        )

        # Card 1: CSNK2A1 + Silmitasertib
        draw_studio_card(
            canvas, (28, 144, 594, 1050),
            "CSNK2A1 (CK2α) + Silmitasertib",
            "FDA Orphan oral inhibitor (CX-4945) — blocks YBX1:pS174 splicing hub",
            top_stripe=(5, 150, 105),
        )
        draw_kpi_pill(
            canvas, 44, 210, 534,
            [
                "Pred. IC50 = 13.4 nM   |   Binder Prob = 0.922   |   ligand_ipTM = 0.990",
                "274.6× Selective over Best Matched Decoy (Celecoxib: 3.69 μM)",
            ],
            bg_rgb=(236, 253, 245), border_rgb=(52, 211, 153),
        )
        canvas.paste(ck2_frames[fi], (44, 272))

        # Bottom RDKit 2D chemical card inside Card 1
        draw = ImageDraw.Draw(canvas)
        draw.rounded_rectangle([44, 804, 578, 1036], radius=12, fill=WELL_BG, outline=(203, 213, 225), width=1)
        draw.rounded_rectangle([56, 816, 288, 942], radius=8, fill=(255, 255, 255), outline=(226, 232, 240), width=1)
        canvas.paste(rd_silm, (60, 820))
        draw.text((302, 820), "Silmitasertib (CX-4945)", fill=TEXT_NAVY, font=FONT_KPI)
        draw.text((302, 844), "ChEMBL1230165  |  Phase II", fill=TEXT_SLATE, font=FONT_SMALL)
        draw.text((302, 866), "MW: 349.8 Da  |  TPSA: 75.1 Å²", fill=TEXT_SLATE, font=FONT_SMALL)
        draw.text((302, 888), "cLogP: 4.88   |  PAINS: 0 alerts", fill=TEXT_SLATE, font=FONT_SMALL)
        draw.text((302, 914), "Hinge H-bonds: <= 3.6 Å (Orange)", fill=(180, 83, 9), font=FONT_SMALL)
        draw_legend_footer(
            canvas, (56, 952, 566, 1026),
            [
                ((13, 173, 117), "Silmitasertib (13.4 nM)", "circle"),
                ((217, 179, 115), "ATP-Cleft Sidechains", "box"),
                ((51, 92, 158), "CK2α N/C-Lobe Ribbon", "box"),
                ((234, 88, 12), "Polar Hinge Contacts", "dash"),
            ],
        )

        # Card 2: 3q26 PRKCI + Sotrastaurin
        draw_studio_card(
            canvas, (612, 144, 1178, 1050),
            "3q26 PRKCI (PKCι) + Sotrastaurin",
            "Oral Phase II inhibitor (AEB071) — blocks NUMBL:pS324 polarity loss",
            top_stripe=(234, 88, 12),
        )
        draw_kpi_pill(
            canvas, 628, 210, 534,
            [
                "Pred. IC50 = 24.5 nM   |   ligand_ipTM = 0.989   |   pLDDT = 81.0",
                "606.5× Selective over EGFR Decoy Gefitinib (14.87 μM Rejected)",
            ],
            bg_rgb=(255, 247, 237), border_rgb=(251, 146, 60),
        )
        canvas.paste(prk_frames[fi], (628, 272))

        draw.rounded_rectangle([628, 804, 1162, 1036], radius=12, fill=WELL_BG, outline=(203, 213, 225), width=1)
        draw.rounded_rectangle([640, 816, 872, 942], radius=8, fill=(255, 255, 255), outline=(226, 232, 240), width=1)
        canvas.paste(rd_sotr, (644, 820))
        draw.text((886, 820), "Sotrastaurin (AEB071)", fill=TEXT_NAVY, font=FONT_KPI)
        draw.text((886, 844), "ChEMBL565612   |  Phase II Oral", fill=TEXT_SLATE, font=FONT_SMALL)
        draw.text((886, 866), "MW: 438.5 Da  |  TPSA: 94.2 Å²", fill=TEXT_SLATE, font=FONT_SMALL)
        draw.text((886, 888), "cLogP: 2.43   |  PAINS: 0 alerts", fill=TEXT_SLATE, font=FONT_SMALL)
        draw.text((886, 914), "CRT0066854 Back-Up: 516 nM", fill=(2, 132, 199), font=FONT_SMALL)
        draw_legend_footer(
            canvas, (640, 952, 1150, 1026),
            [
                ((242, 115, 20), "Sotrastaurin (24.5 nM)", "circle"),
                ((217, 179, 115), "PRKCI Pocket Sidechains", "box"),
                ((51, 92, 158), "PRKCI Kinase Domain", "box"),
                ((234, 88, 12), "Polar Hinge Contacts", "dash"),
            ],
        )

        # Right Column Top: 18-Pair Boltz-2 Selectivity Benchmark
        draw_studio_card(
            canvas, (1196, 144, 1892, 586),
            "Boltz-2 All-Atom Selectivity: AUROC = 1.000 (p = 2.29e-5)",
            "18 kinase-ligand co-foldings: 8 cognate inhibitors vs. 10 EGFR/COX-2 decoys",
            top_stripe=(2, 132, 199),
        )
        fig_af, ax_af = plt.subplots(figsize=(6.65, 3.55), dpi=100, facecolor="white")
        ax_af.set_facecolor("#FFFFFF")
        ax_af.axhspan(6.0, 8.75, color="#ECFDF5", alpha=0.85)
        ax_af.axhspan(3.30, 6.0, color="#FFF1F2", alpha=0.75)
        ax_af.axhline(6.0, color="#D97706", linestyle="--", lw=1.2)
        ax_af.text(4.52, 6.12, "1 μM Cutoff", color="#B45309", fontsize=8.2, ha="right", fontweight="bold")

        n_show = max(3, int(round(reveal * len(lg_df))))
        sub_lg = lg_df.iloc[:n_show]
        for _, r in sub_lg.iterrows():
            is_act = r["pair_category"] == "Cognate_Active_Inhibitor"
            xp = k_map[r["kinase_gene"]] + (-0.14 if is_act else 0.14)
            ax_af.scatter(
                xp, r["pIC50"],
                c="#059669" if is_act else "#E11D48",
                marker="o" if is_act else "X",
                s=95 if is_act else 85,
                edgecolors="white", linewidths=0.9, zorder=5,
            )
            if is_act and r["compound_name"] in ("Silmitasertib", "Sotrastaurin", "FRAX597", "MRT67307", "H-89"):
                ax_af.text(xp - 0.06, float(r["pIC50"]) + 0.16, f"{r['compound_name']}\n({r['pred_IC50_nM']:.0f} nM)", fontsize=7.3, color="#065F46", ha="center", fontweight="bold")

        ax_af.scatter([], [], c="#059669", marker="o", s=80, label="Cognate Active Inhibitors (Median 131 nM)")
        ax_af.scatter([], [], c="#E11D48", marker="X", s=80, label="Gefitinib / Celecoxib Decoys (Median 20.7 μM; 157× Gap)")
        ax_af.set_xticks(range(5))
        ax_af.set_xticklabels(kinases, fontsize=9.4, fontweight="bold", color="#0F172A")
        ax_af.set_xlim(-0.65, 4.65)
        ax_af.set_ylim(3.30, 8.75)
        ax_af.set_ylabel("Predicted Potency (pIC50)", fontsize=9.6, fontweight="bold", color="#0F172A")
        ax_af.grid(True, color="#E2E8F0", lw=0.7)
        ax_af.spines["top"].set_visible(False)
        ax_af.spines["right"].set_visible(False)
        ax_af.tick_params(colors="#475569", labelsize=8.6)
        ax_af.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.1)
        fig_af.tight_layout(pad=0.7)
        canvas.paste(fig_to_pil(fig_af), (1210, 212))
        plt.close(fig_af)

        # Right Column Bottom: CellGemma E4B Leading-Edge Reversal vs EGFR Escape
        draw_studio_card(
            canvas, (1196, 604, 1892, 1050),
            "CellGemma E4B Perturbation: Resolving EGFR-TKI Escape",
            "Two-stage residual perturbation on primary leading-edge p-EMT cells",
            top_stripe=(124, 58, 237),
        )
        fig_cg, ax_cg = plt.subplots(figsize=(6.65, 3.60), dpi=100, facecolor="white")
        ax_cg.set_facecolor("#FFFFFF")
        bar_specs = [
            ("COMBO_CRT0066854_PLUS_FRAX597", "3q26 + 11q13 Dual:\nCRT + FRAX597", "#059669", "-FSTL3/-TRAF6 | +OXPHOS"),
            ("COMBO_CRT0066854_PLUS_Silmitasertib", "Core Loop Dual:\nCRT + Silmitasertib", "#0284C7", "-SF3B1/-PIEZO1 | 0% MMP1"),
            ("KO_06_CSNK2A1", "Single CRISPR KO:\nCSNK2A1 Alone", "#8B5CF6", "+MMP1 Collagenase Rebound"),
            ("DRUG_Gefitinib", "EGFR TKI Control:\nGefitinib (1 μM)", "#E11D48", "+ENG/+HEY2/+STMN2 Escape!"),
            ("DRUG_Celecoxib", "Non-Kinase Decoy:\nCelecoxib", "#64748B", "No Splice-Kinase Reversal"),
        ]
        yp = np.arange(len(bar_specs))
        vals = [float(cg_df.loc[pid, "Net_Transcriptomic_Reversal_Score"]) * reveal for pid, _, _, _ in bar_specs]
        cols = [c for _, _, c, _ in bar_specs]
        ax_cg.axvspan(0, 3.30, color="#F0FDF4", alpha=0.65)
        ax_cg.axvspan(-1.15, 0, color="#FFF1F2", alpha=0.65)
        ax_cg.barh(yp, vals, color=cols, height=0.56, edgecolor="#0F172A", linewidth=0.6, zorder=4)
        ax_cg.axvline(0.0, color="#0F172A", lw=1.1, zorder=5)

        if reveal > 0.72:
            for i, (v, (_, _, col, note)) in enumerate(zip(vals, bar_specs)):
                if v >= 0:
                    ax_cg.text(v + 0.05, i, f"+{v:.2f} ({note})", va="center", ha="left", fontsize=7.6, color="#0F172A", fontweight="bold")
                else:
                    ax_cg.text(0.05, i, f"{v:.2f} ({note})", va="center", ha="left", fontsize=7.6, color="#9F1239", fontweight="bold")

        ax_cg.invert_yaxis()
        ax_cg.set_yticks(yp)
        ax_cg.set_yticklabels([lbl for _, lbl, _, _ in bar_specs], fontsize=8.4, fontweight="bold", color="#0F172A")
        ax_cg.set_xlim(-1.05, 3.30)
        ax_cg.set_xlabel("CellGemma Net Multi-Axis Invasive-Front Reversal Score", fontsize=9.2, fontweight="bold", color="#0F172A")
        ax_cg.grid(True, axis="x", color="#E2E8F0", lw=0.7)
        ax_cg.spines["top"].set_visible(False)
        ax_cg.spines["right"].set_visible(False)
        ax_cg.tick_params(colors="#475569", labelsize=8.4)
        fig_cg.tight_layout(pad=0.7)
        canvas.paste(fig_to_pil(fig_cg), (1210, 672))
        plt.close(fig_cg)

        if preview_only:
            out_prev = WORK_DIR / "composite_preview_S3_v2.png"
            canvas.save(out_prev)
            print(f"[PREVIEW S3 v2] Saved {out_prev} in {time.time() - t_start:.1f}s")
            return

        frames_out.append(np.asarray(canvas))

    save_mp4_and_gif(
        frames_out,
        VID_DIR / "Supplementary_Video_S3_v2_PyMOL3D_Pocket_Selectivity_and_EGFR_Escape.mp4",
        VID_DIR / "Supplementary_Video_S3_v2_Demo.gif",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview-only", action="store_true")
    parser.add_argument("--video", choices=["all", "s1", "s2", "s3"], default="all")
    args = parser.parse_args()

    try:
        if args.video in ("all", "s1"):
            render_video_s1_v2(preview_only=args.preview_only)
        if args.video in ("all", "s2"):
            render_video_s2_v2(preview_only=args.preview_only)
        if args.video in ("all", "s3"):
            render_video_s3_v2(preview_only=args.preview_only)
    finally:
        cmd.quit()


if __name__ == "__main__":
    main()
