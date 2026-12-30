"""List the paper examples or run one script in its own working directory.

    python run.py --list
    python run.py poisson-energy
    python run.py j2-kinematic --help

The neural solvers use PyTorch and NumPy. Individual cases also use SciPy,
Matplotlib, pyevtk, PyVista and meshio. The beam reference uses legacy FEniCS
(dolfin). Run the two ParaView traces with pvpython.
"""

import argparse
import os
from pathlib import Path
import runpy
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
BEAM = "dem_hyperelasticity/Beam2D"
CASES = {
    "5.1  Poisson equation": {
        "poisson-strong": "Poisson/Poisson_strong.py",
        "poisson-weak": "Poisson/Poisson_weak.py",
        "poisson-energy": "Poisson/Poisson_energy.py",
        "poisson-compare": "Poisson/plot_method_error_comparison.py",
        "poisson-study": "Poisson/Poisson_weak_mn_study.py",
        "poisson-plot-study": "Poisson/plot_weak_mn_study.py",
    },
    "5.2  Elastic plate with a central hole": {
        "plate-pinn": "elasticity_plate/PINNs/PINNs_plate_hole.py",
        "plate-dem": "elasticity_plate/DEM_plate_hole/plate_hole/Plate_hole_DEM_triangle.py",
        "plate-errors": "elasticity_plate/error_evolution.py",
        "plate-profiles": "elasticity_plate/interface.py",
        "plate-reference": "elasticity_plate/error_contourf.py",
        "plate-paraview": "elasticity_plate/prediction.py",
    },
    "5.3  Hyperelastic cantilever beam": {
        "beam-fem": f"{BEAM}/Beam2D4x1NeoHook_FEM.py",
        "beam-monte-carlo": f"{BEAM}/Beam2D_4x1_NeoHook_mont_KAN.py",
        "beam-trapezoid": f"{BEAM}/Beam2D_4x1_NeoHook_Trip_KAN.py",
        "beam-simpson": f"{BEAM}/Beam2D_4x1_NeoHook_Simp_KAN.py",
        "beam-all-rules": f"{BEAM}/chain_hyper.py",
        "beam-errors": f"{BEAM}/plot_error.py",
        "beam-profiles": f"{BEAM}/plot_position.py",
        "beam-paraview": f"{BEAM}/dis_y_error_contour.py",
    },
    "6.1  J2 plasticity": {
        f"j2-{law}{suffix}": f"J2_plasticity/{law}/{script}.py"
        for law in ("isotropic", "kinematic")
        for suffix, script in (
            ("", "run_plate_hole_2d_example"),
            ("-timing", "benchmark_selected_steps_timing"),
            ("-plot", "plot_saved_vtk_comparison"),
        )
    },
}


def main():
    parser = argparse.ArgumentParser(
        usage="python run.py [--list] [case] [J2 options]",
        description="Run one example. With no arguments, list the scripts without running them.",
    )
    parser.add_argument("--list", action="store_true", help="show cases by paper section")
    parser.add_argument("case", nargs="?")
    parser.add_argument("options", nargs=argparse.REMAINDER, help="options for the selected J2 script")
    args = parser.parse_args()
    if args.list or not args.case:
        for section, cases in CASES.items():
            print(f"\n{section}")
            for name, path in cases.items():
                print(f"  {name:<23} {path}")
        print("""
Run solvers before plotting. For the beam, run beam-fem before beam-all-rules
or point INCRE_DEM_BEAM_FEM to an existing E=1000 reference directory.
For plate comparisons, set INCRE_DEM_ABAQUS to a folder with U_mag.npy and
MISES.npy in training-point order. The optional line profiles use openpyxl
with hole_abaqus_x=0.xlsx and hole_abaqus_y=0.xlsx in the same folder.
INCRE_DEM_ABAQUS also accepts the original elasticity_plate directory.
Use pvpython for the ParaView cases. Each J2 case accepts --help.""")
        return 0

    scripts = {name: path for cases in CASES.values() for name, path in cases.items()}
    if args.case not in scripts:
        parser.error(f"Unknown case {args.case!r}. Use --list to see the available cases.")
    if args.options and not args.case.startswith("j2-"):
        parser.error("Only J2 cases accept additional arguments.")
    script = ROOT / scripts[args.case]
    if args.case.endswith("-paraview"):
        # Keep the current pvpython session and its rendering options.
        try:
            runpy.run_path(str(script), run_name="__main__")
        except ModuleNotFoundError as exc:
            if exc.name != "paraview":
                raise
            parser.error(f"Use pvpython run.py {args.case} for this case.")
        return 0
    env = os.environ.copy()
    for key in ("INCRE_DEM_ABAQUS", "INCRE_DEM_BEAM_FEM"):
        if env.get(key):
            env[key] = str(Path(env[key]).expanduser().resolve())
    command = [sys.executable, "-B", script.name, *args.options]
    return subprocess.run(command, cwd=script.parent, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
