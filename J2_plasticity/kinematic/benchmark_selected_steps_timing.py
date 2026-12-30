import argparse
import csv
import os
import time
from collections import defaultdict

import numpy as np
import torch

import DEM_Lib as dem_lib
import FEM_J2_Validation as fem


class TimerStats:
    def __init__(self):
        self.seconds = defaultdict(float)
        self.calls = defaultdict(int)

    def add(self, name, elapsed):
        self.seconds[name] += elapsed
        self.calls[name] += 1


def synchronize_torch():
    if dem_lib.dev.type == "cuda":
        torch.cuda.synchronize(dem_lib.dev)


def write_results(path, rows):
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_row(row):
    print(
        "{method} step {step}: total={total_step_s:.6f}s, "
        "balance={equilibrium_s:.6f}s, constitutive={constitutive_s:.6f}s, "
        "other={other_s:.6f}s".format(**row),
        flush=True,
    )


def add_percentages(row):
    total = max(row["total_step_s"], 1e-30)
    row["equilibrium_percent"] = 100.0 * row["equilibrium_s"] / total
    row["constitutive_percent"] = 100.0 * row["constitutive_s"] / total
    row["other_percent"] = 100.0 * row["other_s"] / total
    return row


def run_fem(args, points, cells, schedule, target_steps, rows):
    mat = fem.Material(
        args.young,
        args.poisson,
        args.yield_stress,
        args.hardening,
        args.law,
    )
    n_gauss = len(fem.gauss_points())
    states = (
        np.zeros((len(cells), n_gauss, 4), dtype=float),
        np.zeros((len(cells), n_gauss), dtype=float),
        np.zeros((len(cells), n_gauss, 4), dtype=float),
    )
    displacement = np.zeros(2 * len(points), dtype=float)
    tracker = {"stats": None}
    tangent_depth = {"value": 0}

    original_material_update = fem.material_update
    original_numerical_tangent = fem.numerical_tangent
    original_assemble = fem.assemble
    original_spsolve = fem.spsolve

    def timed_material_update(*call_args, **call_kwargs):
        stats = tracker["stats"]
        if stats is None:
            return original_material_update(*call_args, **call_kwargs)
        stats.calls["material_update"] += 1
        if tangent_depth["value"]:
            return original_material_update(*call_args, **call_kwargs)
        start = time.perf_counter()
        try:
            return original_material_update(*call_args, **call_kwargs)
        finally:
            stats.add("constitutive", time.perf_counter() - start)

    def timed_numerical_tangent(*call_args, **call_kwargs):
        stats = tracker["stats"]
        if stats is None:
            return original_numerical_tangent(*call_args, **call_kwargs)
        stats.calls["numerical_tangent"] += 1
        start = time.perf_counter()
        tangent_depth["value"] += 1
        try:
            return original_numerical_tangent(*call_args, **call_kwargs)
        finally:
            tangent_depth["value"] -= 1
            stats.add("constitutive", time.perf_counter() - start)

    def timed_assemble(*call_args, **call_kwargs):
        stats = tracker["stats"]
        if stats is None:
            return original_assemble(*call_args, **call_kwargs)
        start = time.perf_counter()
        try:
            return original_assemble(*call_args, **call_kwargs)
        finally:
            stats.add("assembly_total", time.perf_counter() - start)

    def timed_spsolve(*call_args, **call_kwargs):
        stats = tracker["stats"]
        if stats is None:
            return original_spsolve(*call_args, **call_kwargs)
        start = time.perf_counter()
        try:
            return original_spsolve(*call_args, **call_kwargs)
        finally:
            stats.add("linear_solve", time.perf_counter() - start)

    fem.material_update = timed_material_update
    fem.numerical_tangent = timed_numerical_tangent
    fem.assemble = timed_assemble
    fem.spsolve = timed_spsolve
    try:
        for step in range(1, max(target_steps) + 1):
            applied_disp = schedule[step]
            stats = TimerStats() if step in target_steps else None
            tracker["stats"] = stats
            start = time.perf_counter() if stats is not None else None
            displacement, states, cell_out, reaction, iterations = fem.solve_step(
                points,
                cells,
                displacement,
                states,
                mat,
                args.ly,
                applied_disp,
                args.fem_max_iter,
                args.fem_tol,
            )
            if stats is None:
                print("FEM completed step {}".format(step), flush=True)
                continue

            total = time.perf_counter() - start
            constitutive = stats.seconds["constitutive"]
            assembly_excluding_constitutive = max(
                0.0, stats.seconds["assembly_total"] - constitutive
            )
            equilibrium = (
                assembly_excluding_constitutive + stats.seconds["linear_solve"]
            )
            row = add_percentages(
                {
                    "method": "FEM",
                    "step": step,
                    "device": "CPU",
                    "nodes": len(points),
                    "elements": len(cells),
                    "applied_disp": applied_disp,
                    "total_step_s": total,
                    "equilibrium_s": equilibrium,
                    "constitutive_s": constitutive,
                    "other_s": max(0.0, total - equilibrium - constitutive),
                    "iterations": iterations,
                    "iteration_limit": args.fem_max_iter,
                    "solver_tolerance": args.fem_tol,
                    "lbfgs_max_iter": "",
                    "constitutive_calls": stats.calls["material_update"],
                    "tangent_calls": stats.calls["numerical_tangent"],
                    "closure_calls": "",
                    "loss_forward_s": "",
                    "backward_s": "",
                    "mean_mises": float(np.mean(cell_out["mises"])),
                    "reaction": reaction,
                    "detail": (
                        "balance = assembly excluding constitutive + sparse solve"
                    ),
                }
            )
            rows.append(row)
            write_results(args.output, rows)
            print_row(row)
    finally:
        tracker["stats"] = None
        fem.material_update = original_material_update
        fem.numerical_tangent = original_numerical_tangent
        fem.assemble = original_assemble
        fem.spsolve = original_spsolve


def configure_dem(args, points, cells, schedule):
    kinematic = args.law == "kinematic"

    def flow_stress(peeq):
        if kinematic:
            return args.yield_stress + 0.0 * peeq
        return args.yield_stress + args.hardening * peeq

    def hardening_modulus(peeq):
        return args.hardening + 0.0 * peeq

    domain = {
        "Energy": torch.from_numpy(points),
        "EleConn": torch.from_numpy(cells).long(),
        "nE": len(cells),
        "nN": len(points),
        "BB": [args.lx, args.ly],
        "dim": 2,
    }
    settings = [
        kinematic,
        flow_stress,
        hardening_modulus,
        schedule,
        np.full(len(schedule) - 1, args.dem_rel_tol),
        len(schedule) - 1,
        args.dem_optimizer_steps,
        args.dem_newton_iterations,
        2,
        args.young,
        args.poisson,
        args.yield_stress,
        os.getcwd() + os.sep,
        True,
    ]
    network = dem_lib.S_Net(2, args.dem_neurons, 2, args.dem_activation)
    network.reset_parameters()
    return dem_lib.DeepMixedMethod([network, args.dem_lr, domain, settings])


def run_dem(args, points, cells, schedule, target_steps, rows):
    dem = configure_dem(args, points, cells, schedule)
    optimizer = torch.optim.LBFGS(
        dem.S_Net.parameters(),
        lr=args.dem_lr,
        max_iter=args.dem_lbfgs_max_iter,
        line_search_fn="strong_wolfe",
        tolerance_change=1e-8,
        tolerance_grad=1e-8,
    )
    elem_info = dem_lib.prep_b_physical_quad(
        dem_lib.nodesEn, dem_lib.EleConn, dem.domain["nE"]
    )
    n_gauss = elem_info[0].shape[1]
    eps_p = torch.zeros(
        (dem.domain["nE"], n_gauss, 4),
        dtype=dem_lib.nodesEn.dtype,
        device=dem_lib.dev,
    )
    peeq = torch.zeros(
        (dem.domain["nE"], n_gauss),
        dtype=dem_lib.nodesEn.dtype,
        device=dem_lib.dev,
    )
    alpha = torch.zeros_like(eps_p)
    tracker = {"stats": None, "phase": "optimization"}
    original_radial_return = dem_lib.radial_return_2d

    def timed_radial_return(*call_args, **call_kwargs):
        stats = tracker["stats"]
        if stats is None:
            return original_radial_return(*call_args, **call_kwargs)
        synchronize_torch()
        start = time.perf_counter()
        try:
            return original_radial_return(*call_args, **call_kwargs)
        finally:
            synchronize_torch()
            stats.add(
                "constitutive_" + tracker["phase"],
                time.perf_counter() - start,
            )

    dem_lib.radial_return_2d = timed_radial_return
    try:
        for step in range(1, max(target_steps) + 1):
            applied_disp = schedule[step]
            dem.applied_disp = applied_disp
            stats = TimerStats() if step in target_steps else None
            tracker["stats"] = stats
            tracker["phase"] = "optimization"
            losses = []

            synchronize_torch()
            step_start = time.perf_counter() if stats is not None else None
            optimization_start = time.perf_counter() if stats is not None else None
            for _ in range(args.dem_optimizer_steps):

                def closure():
                    if stats is None:
                        optimizer.zero_grad()
                        loss = dem.loss_function(
                            applied_disp, eps_p, peeq, alpha, elem_info
                        )
                        loss.backward(retain_graph=True)
                        losses.append(loss.item())
                        return loss

                    synchronize_torch()
                    closure_start = time.perf_counter()
                    optimizer.zero_grad()

                    synchronize_torch()
                    forward_start = time.perf_counter()
                    loss = dem.loss_function(
                        applied_disp, eps_p, peeq, alpha, elem_info
                    )
                    synchronize_torch()
                    stats.add(
                        "loss_forward", time.perf_counter() - forward_start
                    )

                    synchronize_torch()
                    backward_start = time.perf_counter()
                    loss.backward(retain_graph=True)
                    synchronize_torch()
                    stats.add("backward", time.perf_counter() - backward_start)

                    losses.append(loss.item())
                    stats.add(
                        "closure_total", time.perf_counter() - closure_start
                    )
                    return loss

                synchronize_torch()
                optimizer_start = time.perf_counter() if stats is not None else None
                optimizer.step(closure)
                synchronize_torch()
                if stats is not None:
                    stats.add(
                        "optimizer_step",
                        time.perf_counter() - optimizer_start,
                    )
                if dem_lib.convergence_check(losses, args.dem_rel_tol):
                    break

            synchronize_torch()
            optimization_total = (
                time.perf_counter() - optimization_start
                if stats is not None
                else None
            )

            tracker["phase"] = "state_update"
            state_start = time.perf_counter() if stats is not None else None
            with torch.no_grad():
                u_pred = dem.getUP(dem_lib.nodesEn, applied_disp)
                data = dem_lib.le_gauss_2d(
                    u_pred,
                    dem.domain["nE"],
                    dem_lib.EleConn,
                    elem_info,
                    eps_p,
                    peeq,
                    alpha,
                    True,
                )
            synchronize_torch()
            state_update_total = (
                time.perf_counter() - state_start
                if stats is not None
                else None
            )
            eps_p = data[2].detach()
            peeq = data[3].detach()
            alpha = data[4].detach()

            if stats is None:
                print("DEM completed step {}".format(step), flush=True)
                continue

            total = time.perf_counter() - step_start
            constitutive_optimization = stats.seconds[
                "constitutive_optimization"
            ]
            constitutive = (
                constitutive_optimization
                + stats.seconds["constitutive_state_update"]
            )
            equilibrium = max(
                0.0, optimization_total - constitutive_optimization
            )
            state_other = max(
                0.0,
                state_update_total - stats.seconds["constitutive_state_update"],
            )
            _, dev = dem_lib.decomposition_2d(data[1])
            row = add_percentages(
                {
                    "method": "DEM",
                    "step": step,
                    "device": str(dem_lib.dev),
                    "nodes": len(points),
                    "elements": len(cells),
                    "applied_disp": applied_disp,
                    "total_step_s": total,
                    "equilibrium_s": equilibrium,
                    "constitutive_s": constitutive,
                    "other_s": max(0.0, total - equilibrium - constitutive),
                    "iterations": stats.calls["optimizer_step"],
                    "iteration_limit": args.dem_optimizer_steps,
                    "solver_tolerance": args.dem_rel_tol,
                    "lbfgs_max_iter": args.dem_lbfgs_max_iter,
                    "constitutive_calls": (
                        stats.calls["constitutive_optimization"]
                        + stats.calls["constitutive_state_update"]
                    ),
                    "tangent_calls": "",
                    "closure_calls": stats.calls["closure_total"],
                    "loss_forward_s": stats.seconds["loss_forward"],
                    "backward_s": stats.seconds["backward"],
                    "state_update_other_s": state_other,
                    "mean_mises": float(
                        dem_lib.mises_stress_2d(dev).mean().detach().cpu()
                    ),
                    "reaction": "",
                    "detail": (
                        "balance = optimization excluding radial-return forward; "
                        "autograd includes coupled constitutive backward"
                    ),
                }
            )
            rows.append(row)
            write_results(args.output, rows)
            print_row(row)
    finally:
        tracker["stats"] = None
        dem_lib.radial_return_2d = original_radial_return


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Advance the complete loading history and time FEM/DEM work at "
            "selected load steps."
        )
    )
    parser.add_argument("--method", choices=["both", "fem", "dem"], default="both")
    parser.add_argument(
        "--steps",
        type=int,
        nargs="+",
        default=[10, 20, 30],
        help="One-based load-step numbers to record.",
    )
    parser.add_argument(
        "--output",
        default="selected_steps_timing.csv",
        help="CSV file updated after every recorded step.",
    )
    parser.add_argument("--nx", type=int, default=100)
    parser.add_argument("--ny", type=int, default=100)
    parser.add_argument("--lx", type=float, default=4.0)
    parser.add_argument("--ly", type=float, default=4.0)
    parser.add_argument("--hole-radius", type=float, default=0.65)
    parser.add_argument(
        "--disp-schedule",
        type=float,
        nargs="+",
        default=None,
        help="Full schedule including the initial displacement at index 0.",
    )
    parser.add_argument("--young", type=float, default=1000.0)
    parser.add_argument("--poisson", type=float, default=0.3)
    parser.add_argument("--yield-stress", type=float, default=50.0)
    parser.add_argument("--hardening", type=float, default=500.0)
    parser.add_argument("--law", choices=["isotropic", "kinematic"], default="kinematic")
    parser.add_argument("--fem-max-iter", type=int, default=20)
    parser.add_argument("--fem-tol", type=float, default=1e-8)
    parser.add_argument("--dem-neurons", type=int, default=40)
    parser.add_argument(
        "--dem-activation",
        choices=["tanh", "relu", "rrelu", "sigmoid"],
        default="tanh",
    )
    parser.add_argument("--dem-lr", type=float, default=0.5)
    parser.add_argument("--dem-optimizer-steps", type=int, default=20)
    parser.add_argument("--dem-lbfgs-max-iter", type=int, default=200)
    parser.add_argument("--dem-newton-iterations", type=int, default=1)
    parser.add_argument("--dem-rel-tol", type=float, default=1e-6)
    return parser.parse_args()


def main():
    args = parse_args()
    target_steps = sorted(set(args.steps))
    if not target_steps or target_steps[0] < 1:
        raise ValueError("--steps must contain positive one-based step numbers.")

    schedule = (
        args.disp_schedule
        if args.disp_schedule is not None
        else fem.default_plate_schedule()
    )
    if max(target_steps) >= len(schedule):
        raise ValueError(
            "Schedule has {} load steps, but step {} was requested.".format(
                len(schedule) - 1, max(target_steps)
            )
        )

    points, cells = fem.make_plate_hole_mesh(
        args.nx,
        args.ny,
        args.lx,
        args.ly,
        args.hole_radius,
    )
    print(
        "Mesh: {} nodes, {} elements; recording steps {}".format(
            len(points), len(cells), target_steps
        ),
        flush=True,
    )
    print(
        "Target displacements: {}".format(
            {step: schedule[step] for step in target_steps}
        ),
        flush=True,
    )

    rows = []
    if args.method in ("both", "fem"):
        run_fem(args, points, cells, schedule, target_steps, rows)
    if args.method in ("both", "dem"):
        run_dem(args, points, cells, schedule, target_steps, rows)

    write_results(args.output, rows)
    print("Timing CSV: " + os.path.abspath(args.output), flush=True)
    if args.method in ("both", "dem"):
        print(
            "DEM note: radial-return forward time is isolated as constitutive "
            "time; its backward/autograd cost remains in balance/optimization "
            "time.",
            flush=True,
        )


if __name__ == "__main__":
    main()
