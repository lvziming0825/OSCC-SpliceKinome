# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""
Top-level deterministic orchestrator for Stage 1A (mod01-cohort-harvester -> CP1).
Executes Scripts 01 -> 04 sequentially via `uv run` and halts at Checkpoint CP1.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOD01_SCRIPTS = ROOT / ".agents" / "skills" / "mod01-cohort-harvester" / "scripts"

STEPS = [
    "01_harvest_purify_clinical_pdc_cohorts.py",
    "02_audit_scrna_spatial_omics.py",
    "03_anchor_seed_genes_mane_uniprot.py",
    "04_validate_and_build_cp1.py",
]


def main() -> None:
    for idx, script_name in enumerate(STEPS, start=1):
        script_path = MOD01_SCRIPTS / script_name
        print(f"=== [Stage 1A Step {idx}/{len(STEPS)}] Running {script_name} ===")
        res = subprocess.run(["uv", "run", str(script_path)], cwd=str(ROOT))
        if res.returncode != 0:
            sys.exit(res.returncode)
    print("=== [HARD STOP AT CP1] Ready for PI review: checkpoints/CP1_纯口腔多组学队列与质谱家底简报.md ===")


if __name__ == "__main__":
    main()
