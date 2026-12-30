import argparse
import csv
import glob
import os
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

try:
    import pyvista as pv
except ImportError:
    pv = None


@dataclass
class Material:
    young: float = 1000.0
    poisson: float = 0.3
    yield_stress: float = 50.0
    hardening: float = 500.0
    law: str = "isotropic"

    @property
    def mu(self):
        return self.young / (2.0 * (1.0 + self.poisson))

    @property
    def lame(self):
        return self.young * self.poisson / ((1.0 + self.poisson) * (1.0 - 2.0 * self.poisson))


def tensor_inner(a, b):
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2] + 2.0 * a[..., 3] * b[..., 3]


def elastic_stress(strain, mat):
    trace = strain[0] + strain[1] + strain[2]
    return np.array([
        mat.lame * trace + 2.0 * mat.mu * strain[0],
        mat.lame * trace + 2.0 * mat.mu * strain[1],
        mat.lame * trace + 2.0 * mat.mu * strain[2],
        2.0 * mat.mu * strain[3],
    ])


def deviatoric(stress):
    mean = (stress[0] + stress[1] + stress[2]) / 3.0
    return np.array([stress[0] - mean, stress[1] - mean, stress[2] - mean, stress[3]])


def mises(stress):
    dev = deviatoric(stress)
    return np.sqrt(1.5 * tensor_inner(dev, dev))


def material_update(strain, ep_old, peeq_old, alpha_old, mat):
    sigma_trial = elastic_stress(strain - ep_old, mat)
    dev = deviatoric(sigma_trial)
    ep_new = ep_old.copy()
    peeq_new = float(peeq_old)
    alpha_new = alpha_old.copy()

    if mat.law == "isotropic":
        q_trial = np.sqrt(1.5 * tensor_inner(dev, dev))
        flow = mat.yield_stress + mat.hardening * peeq_old
        if q_trial <= flow + 1e-12:
            return sigma_trial, ep_new, peeq_new, alpha_new
        dpeeq = (q_trial - flow) / (3.0 * mat.mu + mat.hardening)
        scale = 1.0 - 3.0 * mat.mu * dpeeq / q_trial
        ep_new += 1.5 * dev / q_trial * dpeeq
        peeq_new += dpeeq
        hydro = sigma_trial - dev
        return hydro + scale * dev, ep_new, peeq_new, alpha_new

    alpha_dev = deviatoric(alpha_old)
    xi = dev - alpha_dev
    norm_xi = max(np.sqrt(tensor_inner(xi, xi)), 1e-14)
    f_trial = norm_xi - np.sqrt(2.0 / 3.0) * mat.yield_stress
    if f_trial <= 1e-12:
        return sigma_trial, ep_new, peeq_new, alpha_new
    n = xi / norm_xi
    dgamma = f_trial / (2.0 * mat.mu + 2.0 * mat.hardening / 3.0)
    ep_new += n * dgamma
    peeq_new += np.sqrt(2.0 / 3.0) * dgamma
    sigma_new = elastic_stress(strain - ep_new, mat)
    alpha_new += n * (2.0 / 3.0) * mat.hardening * dgamma
    return sigma_new, ep_new, peeq_new, alpha_new


def numerical_tangent(strain, ep_old, peeq_old, alpha_old, mat):
    c = np.zeros((4, 4), dtype=float)
    h = max(1e-7, 1e-7 * np.linalg.norm(strain))
    for i in range(4):
        plus = strain.copy()
        minus = strain.copy()
        plus[i] += h
        minus[i] -= h
        s_plus = material_update(plus, ep_old, peeq_old, alpha_old, mat)[0]
        s_minus = material_update(minus, ep_old, peeq_old, alpha_old, mat)[0]
        c[:, i] = (s_plus - s_minus) / (2.0 * h)
    return c


def make_box_mesh(nx, ny, lx, ly):
    xs = np.linspace(0.0, lx, nx + 1)
    ys = np.linspace(0.0, ly, ny + 1)
    points = np.array([[x, y] for y in ys for x in xs], dtype=float)

    def node_id(i, j):
        return j * (nx + 1) + i

    cells = []
    for j in range(ny):
        for i in range(nx):
            cells.append([node_id(i, j), node_id(i + 1, j), node_id(i + 1, j + 1), node_id(i, j + 1)])
    return points, np.asarray(cells, dtype=int)


def compact_mesh(points, cells):
    used = np.unique(cells.ravel())
    remap = -np.ones(len(points), dtype=int)
    remap[used] = np.arange(len(used))
    return points[used], remap[cells]


def make_plate_hole_mesh(nx, ny, lx, ly, radius, center=None):
    points, cells = make_box_mesh(nx, ny, lx, ly)
    cx, cy = center if center is not None else (0.5 * lx, 0.5 * ly)
    centers = points[cells].mean(axis=1)
    keep = (centers[:, 0] - cx) ** 2 + (centers[:, 1] - cy) ** 2 >= radius ** 2
    if np.all(keep):
        raise ValueError("Hole radius is too small for this mesh; no elements were removed.")
    return compact_mesh(points, cells[keep])


def write_inp(path, points, cells):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("*Node\n")
        for i, p in enumerate(points, start=1):
            f.write("{}, {:.16g}, {:.16g}\n".format(i, p[0], p[1]))
        f.write("*Element, type=CPE4\n")
        for i, conn in enumerate(cells, start=1):
            f.write("{}, {}\n".format(i, ", ".join(str(v + 1) for v in conn)))


def shape_grad_nat(xi, eta):
    return np.array([
        [-(1.0 - eta) / 4.0, -(1.0 - xi) / 4.0],
        [ (1.0 - eta) / 4.0, -(1.0 + xi) / 4.0],
        [ (1.0 + eta) / 4.0,  (1.0 + xi) / 4.0],
        [-(1.0 + eta) / 4.0,  (1.0 - xi) / 4.0],
    ], dtype=float)


def b_matrix(element_points, xi, eta):
    grad_nat = shape_grad_nat(xi, eta)
    jac = element_points.T @ grad_nat
    det_j = np.linalg.det(jac)
    if det_j <= 0.0:
        raise ValueError("Element has non-positive Jacobian.")
    grad = grad_nat @ np.linalg.inv(jac)
    b = np.zeros((4, 8), dtype=float)
    for a, (dnx, dny) in enumerate(grad):
        col = 2 * a
        b[0, col] = dnx
        b[1, col + 1] = dny
        b[3, col] = 0.5 * dny
        b[3, col + 1] = 0.5 * dnx
    return b, det_j


def gauss_points():
    a = 1.0 / np.sqrt(3.0)
    return [(xi, eta, 1.0) for xi in (-a, a) for eta in (-a, a)]


def plate_hole_bcs(points, ly, applied_disp):
    tol = 1e-10
    fixed = {}
    for n, (x, y) in enumerate(points):
        if abs(x) < tol:
            fixed[2 * n] = 0.0
        if abs(y) < tol:
            fixed[2 * n + 1] = 0.0
        if abs(y - ly) < tol:
            fixed[2 * n + 1] = applied_disp
    return fixed


def assemble(points, cells, u, states, mat, update_states=False, need_stiffness=True):
    ndof = 2 * len(points)
    fint = np.zeros(ndof, dtype=float)
    rows, cols, vals = [], [], []
    weight_mat = np.diag([1.0, 1.0, 1.0, 2.0])
    ep_old, peeq_old, alpha_old = states
    ep_new = ep_old.copy()
    peeq_new = peeq_old.copy()
    alpha_new = alpha_old.copy()
    out = {"mises": [], "peeq": [], "s12": [], "alpha": []}

    for e, conn in enumerate(cells):
        dofs = np.array([2 * n + d for n in conn for d in range(2)], dtype=int)
        xe = points[conn]
        ue = u[dofs]
        cell_mises, cell_peeq, cell_s12, cell_alpha = [], [], [], []
        for g, (xi, eta, wt) in enumerate(gauss_points()):
            b, det_j = b_matrix(xe, xi, eta)
            strain = b @ ue
            sigma, ep_g, peeq_g, alpha_g = material_update(strain, ep_old[e, g], peeq_old[e, g], alpha_old[e, g], mat)
            tangent = numerical_tangent(strain, ep_old[e, g], peeq_old[e, g], alpha_old[e, g], mat)
            weight = wt * det_j
            fint[dofs] += b.T @ weight_mat @ sigma * weight
            if need_stiffness:
                ke = b.T @ weight_mat @ tangent @ b * weight
                rr, cc = np.meshgrid(dofs, dofs, indexing="ij")
                rows.extend(rr.ravel())
                cols.extend(cc.ravel())
                vals.extend(ke.ravel())
            if update_states:
                ep_new[e, g] = ep_g
                peeq_new[e, g] = peeq_g
                alpha_new[e, g] = alpha_g
            cell_mises.append(mises(sigma))
            cell_peeq.append(peeq_g)
            cell_s12.append(sigma[3])
            cell_alpha.append(alpha_g)
        out["mises"].append(float(np.mean(cell_mises)))
        out["peeq"].append(float(np.mean(cell_peeq)))
        out["s12"].append(float(np.mean(cell_s12)))
        out["alpha"].append(np.mean(cell_alpha, axis=0))
    ktan = coo_matrix((vals, (rows, cols)), shape=(ndof, ndof)).tocsr() if need_stiffness else None
    return fint, ktan, (ep_new, peeq_new, alpha_new), {k: np.asarray(v) for k, v in out.items()}


def solve_step(points, cells, u, states, mat, ly, applied_disp, max_iter, tol):
    fixed = plate_hole_bcs(points, ly, applied_disp)
    fixed_dofs = np.array(sorted(fixed), dtype=int)
    fixed_vals = np.array([fixed[d] for d in fixed_dofs], dtype=float)
    all_dofs = np.arange(2 * len(points))
    free_dofs = np.setdiff1d(all_dofs, fixed_dofs)
    u = u.copy()
    u[fixed_dofs] = fixed_vals

    for itr in range(max_iter):
        fint, ktan, _, _ = assemble(points, cells, u, states, mat, update_states=False)
        residual = fint[free_dofs]
        if np.linalg.norm(residual) < tol:
            break
        kff = ktan[free_dofs, :][:, free_dofs]
        du = spsolve(kff, -residual)
        u[free_dofs] += du
        u[fixed_dofs] = fixed_vals
        if np.linalg.norm(du) < tol * max(1.0, np.linalg.norm(u)):
            break

    fint, _, new_states, cell_out = assemble(points, cells, u, states, mat, update_states=True, need_stiffness=False)
    top_dofs = [2 * n + 1 for n, p in enumerate(points) if abs(p[1] - ly) < 1e-10]
    return u, new_states, cell_out, float(np.sum(fint[top_dofs])), itr + 1


def save_vtk(path, points, cells, u, cell_out):
    if pv is None:
        return
    vtk_points = np.column_stack((points, np.zeros(len(points))))
    vtk_cells = np.concatenate([np.full((len(cells), 1), 4, dtype=np.int32), cells], axis=1).ravel()
    grid = pv.UnstructuredGrid(vtk_cells, np.full(len(cells), 9, dtype=np.uint8), vtk_points)
    grid.point_data["Ux"] = u[0::2]
    grid.point_data["Uy"] = u[1::2]
    grid.cell_data["Mises"] = cell_out["mises"]
    grid.cell_data["PEEQ"] = cell_out["peeq"]
    grid.cell_data["S12"] = cell_out["s12"]
    for idx, name in enumerate(["Alpha11", "Alpha22", "Alpha33", "Alpha12"]):
        grid.cell_data[name] = cell_out["alpha"][:, idx]
    grid.save(path)


def add_error_columns(row, name, dem_values, fem_values):
    abs_error = np.abs(np.asarray(dem_values) - np.asarray(fem_values))
    mean_abs = float(np.mean(abs_error))
    scale = max(float(np.mean(np.abs(fem_values))), 1e-12)
    row[name + "_mean_abs"] = mean_abs
    row[name + "_rel_l1"] = mean_abs / scale
    row[name + "_rel_l1_percent"] = 100.0 * row[name + "_rel_l1"]


def compare_dem(step, dem_pattern, points, cells, u, cell_out):
    if not dem_pattern:
        return None
    matches = sorted(glob.glob(dem_pattern.format(step=step, i=step)))
    if not matches:
        return None
    path = matches[0]
    row = {"step": step, "path": path, "status": "ok"}
    if path.lower().endswith(".npz"):
        data = np.load(path)
        if data["points"].shape != points.shape or data["cells"].shape != cells.shape:
            return {"step": step, "path": path, "status": "mesh-mismatch"}
        add_error_columns(row, "Ux", data["U"][:, 0], u[0::2])
        add_error_columns(row, "Uy", data["U"][:, 1], u[1::2])
        add_error_columns(row, "PEEQ", data["peeq"].reshape(-1), cell_out["peeq"])
        add_error_columns(row, "Mises", data["mises"].reshape(-1), cell_out["mises"])
        return row
    if pv is None:
        return None
    grid = pv.read(path)
    add_error_columns(row, "Ux", np.asarray(grid.point_data["Ux"]), u[0::2])
    add_error_columns(row, "Uy", np.asarray(grid.point_data["Uy"]), u[1::2])
    add_error_columns(row, "PEEQ", np.asarray(grid.cell_data["PEEQ"]), cell_out["peeq"])
    add_error_columns(row, "Mises", np.asarray(grid.cell_data["Mises"]), cell_out["mises"])
    return row


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def default_plate_schedule():
    points = [0.0]
    segments = [(0.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 0.0)]
    for start, end in segments:
        points.extend(np.linspace(start, end, 11)[1:].tolist())
    return points


def run(args):
    points, cells = make_plate_hole_mesh(args.nx, args.ny, args.lx, args.ly, args.hole_radius)
    os.makedirs(args.outdir, exist_ok=True)
    if args.write_inp:
        write_inp(os.path.join(args.outdir, "Hole.inp"), points, cells)

    mat = Material(args.young, args.poisson, args.yield_stress, args.hardening, args.law)
    ngp = len(gauss_points())
    states = (
        np.zeros((len(cells), ngp, 4), dtype=float),
        np.zeros((len(cells), ngp), dtype=float),
        np.zeros((len(cells), ngp, 4), dtype=float),
    )
    u = np.zeros(2 * len(points), dtype=float)
    schedule = args.disp_schedule or default_plate_schedule()
    rows, cmp_rows = [], []
    for step, disp in enumerate(schedule[1:], start=1):
        u, states, cell_out, reaction, niter = solve_step(
            points, cells, u, states, mat, args.ly, disp, args.max_iter, args.tol
        )
        rows.append({
            "step": step,
            "applied_disp": disp,
            "engineering_strain": disp / args.ly,
            "mean_mises": float(np.mean(cell_out["mises"])),
            "mean_peeq": float(np.mean(cell_out["peeq"])),
            "top_reaction_y": reaction,
            "nominal_stress": reaction / args.lx,
            "newton_iterations": niter,
        })
        save_vtk(os.path.join(args.outdir, "FEM_Step{}Results.vtk".format(step)), points, cells, u, cell_out)
        cmp = compare_dem(step, args.dem_vtk_pattern, points, cells, u, cell_out)
        if cmp is not None:
            cmp_rows.append(cmp)
        print("FEM plate-hole step {}: disp={}, SvM(mean)={:.6g}, PEEQ(mean)={:.6g}".format(
            step, disp, rows[-1]["mean_mises"], rows[-1]["mean_peeq"]
        ))

    write_csv(os.path.join(args.outdir, "fem_stress_strain.csv"), rows)
    if cmp_rows:
        write_csv(os.path.join(args.outdir, "fem_dem_comparison.csv"), cmp_rows)


def parse_args():
    parser = argparse.ArgumentParser(description="Pure 2D FEM validator for the plate-with-hole DEM example.")
    parser.add_argument("--outdir", default="./FEM_Validation")
    parser.add_argument("--nx", type=int, default=100)
    parser.add_argument("--ny", type=int, default=100)
    parser.add_argument("--lx", type=float, default=4.0)
    parser.add_argument("--ly", type=float, default=4.0)
    parser.add_argument("--hole-radius", type=float, default=0.65)
    parser.add_argument("--young", type=float, default=1000.0)
    parser.add_argument("--poisson", type=float, default=0.3)
    parser.add_argument("--yield-stress", type=float, default=50.0)
    parser.add_argument("--hardening-modulus", "--hardening", dest="hardening", type=float, default=500.0)
    parser.add_argument("--law", choices=["isotropic", "kinematic"], default="isotropic")
    parser.add_argument("--disp-schedule", type=float, nargs="+", default=None)
    parser.add_argument("--max-iter", type=int, default=20)
    parser.add_argument("--tol", type=float, default=1e-8)
    parser.add_argument("--write-inp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dem-vtk-pattern", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
