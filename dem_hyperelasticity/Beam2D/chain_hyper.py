"""Run the three KAN quadrature cases in Section 5.3 after the FEM reference."""

import subprocess
import sys
from pathlib import Path


if __name__ == "__main__":
    beam_dir = Path(__file__).resolve().parent
    for rule in ("mont", "Simp", "Trip"):
        script = f"Beam2D_4x1_NeoHook_{rule}_KAN.py"
        print(f"Running {script}", flush=True)
        subprocess.run([sys.executable, script], cwd=beam_dir, check=True)
