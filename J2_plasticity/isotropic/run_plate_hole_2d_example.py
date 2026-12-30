import argparse
import os
import subprocess
import sys


def run(cmd):
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def default_plate_schedule():
    points = [0.0]
    segments = [(0.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 0.0)]
    for start, end in segments:
        step = (end - start) / 10.0
        points.extend([start + step * i for i in range(1, 11)])
    return points


def parse_args():
    parser = argparse.ArgumentParser(description="Run the 2D plate-with-hole DEM/FEM validation example.")
    parser.add_argument("--outdir", default="./Example2", help="Directory for DEM input and output.")
    parser.add_argument("--fem-check-dir", default="./Example2_FEM_Check")
    parser.add_argument("--nx", type=int, default=100)
    parser.add_argument("--ny", type=int, default=100)
    parser.add_argument("--hole-radius", type=float, default=0.65)
    parser.add_argument("--law", choices=["isotropic", "kinematic"], default="isotropic")
    parser.add_argument("--hardening-modulus", type=float, default=500.0)
    parser.add_argument("--disp-schedule", nargs="+", type=float, default=None)
    parser.add_argument("--dem-neurons", type=int, default=40)
    parser.add_argument("--dem-lbfgs-iterations", type=int, default=20)
    parser.add_argument("--resume-dem", action="store_true")
    parser.add_argument("--force-rerun-dem", action="store_true")
    parser.add_argument("--skip-dem", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    py = sys.executable
    disp_schedule = args.disp_schedule or default_plate_schedule()
    schedule = ["{:.12g}".format(v) for v in disp_schedule]
    mesh_args = [
        "--nx", str(args.nx),
        "--ny", str(args.ny),
        "--hole-radius", str(args.hole_radius),
        "--law", args.law,
        "--hardening", str(args.hardening_modulus),
        "--disp-schedule", *schedule,
    ]

    run([py, "FEM_J2_Validation.py", "--outdir", args.outdir, *mesh_args]) # 运行fem获得结果

    if not args.skip_dem:
        run([
            py, "Plasticity_DEM_GPU.py",
            "--base", args.outdir,
            "--hardening", args.law,
            "--hardening-modulus", str(args.hardening_modulus),
            "--no-reference",
            "--disp-schedule", *schedule,
            "--neurons", str(args.dem_neurons),
            "--lbfgs-iterations", str(args.dem_lbfgs_iterations),
        ] + (["--resume"] if args.resume_dem else []) + (["--force-rerun"] if args.force_rerun_dem else [])) # Run the DEM solver with the same parameters as the FEM solver, and save the DEM results in the same directory.

        dem_pattern = os.path.join(args.outdir, "Step{step}Results.vtk")
        if not os.path.exists(os.path.join(args.outdir, "Step1Results.vtk")):
            dem_pattern = os.path.join(args.outdir, "Step{step}Results.npz")
        run([
            py, "FEM_J2_Validation.py",
            "--outdir", args.fem_check_dir,
            "--dem-vtk-pattern", dem_pattern,
            *mesh_args,
        ]) # fem_check_dir是专门用来存放fem检查结果的目录，里面会有一个fem_dem_comparison.csv文件，记录了每个步骤fem和dem的结果对比数据。
        print("\nComparison table: " + os.path.join(args.fem_check_dir, "fem_dem_comparison.csv"))


if __name__ == "__main__":
    main()
