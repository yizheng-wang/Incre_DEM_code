import argparse
import os

import numpy as np

from DEM_Lib import DeepMixedMethod, S_Net, setup_domain


YM = 1000.0
PR = 0.3
sig_y0 = 50.0
HARDENING_MODULUS = 500.0


def flow_stress_linear(eps_p_eff):
    return sig_y0 + HARDENING_MODULUS * eps_p_eff


def flow_stress_kinematic(eps_p_eff):
    return sig_y0 + 0.0 * eps_p_eff


def hardening_modulus_linear(eps_p_eff):
    return HARDENING_MODULUS + 0.0 * eps_p_eff


def default_plate_schedule():
    points = [0.0]
    segments = [(0.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 0.0)]
    for start, end in segments:
        points.extend(np.linspace(start, end, 11)[1:].tolist())
    return points


def parse_args():
    parser = argparse.ArgumentParser(description="Pure 2D DEM solver for the J2 plate-with-hole example.")
    parser.add_argument("--base", default="./Example2", help="Input/output directory containing Hole.inp.")
    parser.add_argument("--disp-schedule", type=float, nargs="+", default=None)
    parser.add_argument("--hardening", choices=["isotropic", "kinematic"], default="isotropic")
    parser.add_argument("--young", type=float, default=1000.0)
    parser.add_argument("--poisson", type=float, default=0.3)
    parser.add_argument("--yield-stress", type=float, default=50.0)
    parser.add_argument("--hardening-modulus", type=float, default=500.0)
    parser.add_argument("--lr", type=float, default=0.5)
    parser.add_argument("--neurons", type=int, default=40)
    parser.add_argument("--act-fn", choices=["tanh", "relu", "rrelu", "sigmoid"], default="tanh")
    parser.add_argument("--lbfgs-iterations", type=int, default=20)
    parser.add_argument("--newton-iterations", type=int, default=1)
    parser.add_argument("--rel-tol", type=float, default=1e-6)
    parser.add_argument("--no-reference", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Load the latest DEM checkpoint and continue unfinished steps.")
    parser.add_argument("--force-rerun", action="store_true", help="Ignore existing checkpoints and retrain from step 1.")
    return parser.parse_args()


def main():
    global YM, PR, sig_y0, HARDENING_MODULUS
    args = parse_args()
    if args.disp_schedule is None:
        args.disp_schedule = default_plate_schedule()
    YM = args.young
    PR = args.poisson
    sig_y0 = args.yield_stress
    HARDENING_MODULUS = args.hardening_modulus

    base = args.base
    if not base.endswith(os.sep):
        base += os.sep
    os.makedirs(base, exist_ok=True)

    kinematic = args.hardening == "kinematic"
    flow_stress = flow_stress_kinematic if kinematic else flow_stress_linear
    rel_tol = np.ones(len(args.disp_schedule) - 1) * args.rel_tol

    settings = [
        kinematic,
        flow_stress,
        hardening_modulus_linear,
        args.disp_schedule,
        rel_tol,
        len(args.disp_schedule) - 1,
        args.lbfgs_iterations,
        args.newton_iterations,
        2,
        YM,
        PR,
        sig_y0,
        base,
        True,
    ]

    domain = setup_domain(os.path.join(base, "Hole"), [4.0, 4.0])
    print("Number of nodes is ", domain["nN"])
    print("Number of elements is ", domain["nE"])
    print("LR: " + str(args.lr) + ", H: " + str(args.neurons) + ", act fn: " + args.act_fn)
    if args.force_rerun or not args.resume:
        with open(os.path.join(base, "DiffLog"), "w"):
            pass

    snet = S_Net(2, args.neurons, 2, args.act_fn)
    dem = DeepMixedMethod([snet, args.lr, domain, settings])
    ref_file = None if args.no_reference else "Hole"
    all_diff = dem.train_model(args.disp_schedule, ref_file, resume=args.resume, force_rerun=args.force_rerun)
    np.save(os.path.join(base, "AllDiff.npy"), all_diff)


if __name__ == "__main__":
    main()
