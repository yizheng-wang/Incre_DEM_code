import os
import time

import numpy as np
import torch

try:
    import pyvista as pv
except ImportError:
    pv = None


torch.manual_seed(2022)
torch.set_default_dtype(torch.float64)
torch.autograd.set_detect_anomaly(True)

if torch.cuda.is_available():
    print("CUDA is available, running on GPU")
    dev = torch.device("cuda")
else:
    print("CUDA not available, running on CPU")
    dev = torch.device("cpu")
if hasattr(torch, "set_default_device"):
    torch.set_default_device(dev)

CellType = 9
NodePerCell = 4


def setup_domain(file, bounding_box):
    mesh_file = file if str(file).lower().endswith(".inp") else file + ".inp"
    if not os.path.exists(mesh_file):
        raise FileNotFoundError("Mesh file not found: " + mesh_file)

    nodes, elems = [], []
    read_node = False
    read_elem = False
    with open(mesh_file, "r") as fp:
        for line in fp:
            if not line.strip():
                continue
            if "*Node" in line:
                read_node = True
                read_elem = False
                continue
            if "*Element" in line:
                read_node = False
                read_elem = True
                continue
            if "*" in line and read_elem:
                break
            if read_node:
                vals = [float(v) for v in line.replace("\n", "").split(",")[1:]]
                if len(vals) < 2:
                    raise ValueError("2D nodes must contain x and y coordinates.")
                nodes.append(vals[:2])
            elif read_elem:
                conn = [int(v) - 1 for v in line.replace("\n", "").split(",")[1:]]
                if len(conn) != 4:
                    raise ValueError("Pure 2D DEM expects 4-node quad elements only.")
                elems.append(conn)

    nodes = np.asarray(nodes, dtype=float)
    elems = np.asarray(elems, dtype=int)
    if len(nodes) == 0 or len(elems) == 0:
        raise ValueError("No nodes/elements were read from " + mesh_file)

    print("Found 2D quad mesh!")
    return {
        "Energy": torch.from_numpy(nodes),
        "EleConn": torch.from_numpy(elems).long(),
        "nE": len(elems),
        "nN": len(nodes),
        "BB": bounding_box[:2],
        "dim": 2,
    }


class S_Net(torch.nn.Module):
    def __init__(self, d_in, hidden, d_out, act_fn):
        super().__init__()
        self.act_fn = act_fn
        self.linear1 = torch.nn.Linear(d_in, hidden)
        self.linear2 = torch.nn.Linear(hidden, 2 * hidden)
        self.linear3 = torch.nn.Linear(2 * hidden, 4 * hidden)
        self.linear4 = torch.nn.Linear(4 * hidden, 2 * hidden)
        self.linear5 = torch.nn.Linear(2 * hidden, hidden)
        self.linear6 = torch.nn.Linear(hidden, d_out)

    def forward(self, x):
        activations = {
            "tanh": torch.tanh,
            "relu": torch.relu,
            "rrelu": torch.nn.functional.rrelu,
            "sigmoid": torch.sigmoid,
        }
        if self.act_fn not in activations:
            raise ValueError("Unsupported activation function: " + str(self.act_fn))
        act = activations[self.act_fn]
        y = act(self.linear1(x))
        y = act(self.linear2(y))
        y = act(self.linear3(y))
        y = act(self.linear4(y))
        y = act(self.linear5(y))
        return self.linear6(y)

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.normal_(m.weight, mean=0.0, std=0.1)
                torch.nn.init.normal_(m.bias, mean=0.0, std=0.1)


def tensor_inner_2d(a, b):
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2] + 2.0 * a[..., 3] * b[..., 3]


def stress_le_2d(eps):
    lam = YM * PR / ((1.0 + PR) * (1.0 - 2.0 * PR))
    mu = YM / (2.0 * (1.0 + PR))
    trace = eps[:, 0] + eps[:, 1] + eps[:, 2]
    stress = torch.zeros_like(eps)
    stress[:, 0] = lam * trace + 2.0 * mu * eps[:, 0]
    stress[:, 1] = lam * trace + 2.0 * mu * eps[:, 1]
    stress[:, 2] = lam * trace + 2.0 * mu * eps[:, 2]
    stress[:, 3] = 2.0 * mu * eps[:, 3]
    return stress


def decomposition_2d(stress):
    trace = stress[..., 0] + stress[..., 1] + stress[..., 2]
    hydro = torch.zeros_like(stress)
    hydro[..., 0] = trace / 3.0
    hydro[..., 1] = trace / 3.0
    hydro[..., 2] = trace / 3.0
    return hydro, stress - hydro


def mises_stress_2d(dev):
    return torch.sqrt(1.5 * tensor_inner_2d(dev, dev).clamp_min(0.0))


def radial_return_2d(strain, ep_in, peeq_in, alpha_in, kinematic):
    mu = YM / (2.0 * (1.0 + PR))
    ep_out = ep_in.clone()
    peeq_out = peeq_in.clone()
    alpha_out = alpha_in.clone()
    flow_stress = FlowStress(peeq_out) # flow stress 是 屈服应力

    sigma_trial = stress_le_2d(strain - ep_in) # 试应力
    hydro, dev = decomposition_2d(sigma_trial)
    if kinematic:
        _, alpha_dev = decomposition_2d(alpha_out)
        trial_eff = mises_stress_2d(dev - alpha_dev)
    else:
        trial_eff = mises_stress_2d(dev)

    yielded = trial_eff >= flow_stress
    stress = sigma_trial.clone()
    if torch.count_nonzero(yielded) == 0:
        return ep_out, peeq_out, alpha_out, stress

    if not kinematic:
        dpeeq = torch.zeros_like(trial_eff[yielded]) # 只处理进入屈服阶段
        dev_y = dev[yielded]
        for _ in range(Num_Newton_itr):
            hard = HardeningModulus(peeq_out[yielded])
            incr = (trial_eff[yielded] - flow_stress[yielded] - 3.0 * mu * dpeeq) / (3.0 * mu + hard)
            dpeeq = dpeeq + incr
            ep_out[yielded] = ep_out[yielded] + 1.5 * dev_y * (incr / trial_eff[yielded]).unsqueeze(1) # 检查了，是对的
            peeq_out[yielded] = peeq_out[yielded] + incr
            flow_stress[yielded] = FlowStress(peeq_out[yielded])
        scale = 1.0 - 3.0 * mu * dpeeq / trial_eff[yielded]
        stress[yielded] = hydro[yielded] + dev_y * scale.unsqueeze(1)
        return ep_out, peeq_out, alpha_out, stress

    hard = HardeningModulus(peeq_out[yielded])
    _, alpha_dev = decomposition_2d(alpha_out)
    xi = dev - alpha_dev
    norm_xi = torch.sqrt(tensor_inner_2d(xi, xi).clamp_min(1e-30))
    n = xi[yielded] / norm_xi[yielded].unsqueeze(1)
    f_trial = (np.sqrt(3.0 / 2.0) * norm_xi -  sig_y0)[yielded]
    dgamma = f_trial / (3.0 * mu + hard)
    ep_out[yielded] = ep_out[yielded] + n * np.sqrt(3.0 / 2.0) * dgamma.unsqueeze(1)
    peeq_out[yielded] = peeq_out[yielded] + dgamma
    stress[yielded] = stress_le_2d(strain[yielded] - ep_out[yielded])

    delta_h = np.sqrt(2.0 / 3.0) * hard * dgamma
    alpha_out[yielded] = alpha_dev[yielded] + n * delta_h.unsqueeze(1)
    return ep_out, peeq_out, alpha_out, stress


def prep_b_physical_quad(points, conn, n_elem):
    p = points.transpose(0, 1)
    elem_points = torch.stack([p[:, conn[:, i]] for i in range(4)])

    gauss = [-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)]
    b_all = []
    det_all = []
    for xi in gauss:
        for eta in gauss:
            b_nat = torch.tensor([
                [-(1.0 - eta) / 4.0, -(1.0 - xi) / 4.0],
                [ (1.0 - eta) / 4.0, -(1.0 + xi) / 4.0],
                [ (1.0 + eta) / 4.0,  (1.0 + xi) / 4.0],
                [-(1.0 + eta) / 4.0,  (1.0 - xi) / 4.0],
            ], dtype=points.dtype, device=points.device)
            dpx = torch.einsum("ij,iq->qj", elem_points[:, 0, :], b_nat)
            dpy = torch.einsum("ij,iq->qj", elem_points[:, 1, :], b_nat)
            jac = torch.reshape(torch.transpose(torch.cat((dpx, dpy), dim=0), 0, 1), [n_elem, 2, 2])
            jac_inv = torch.linalg.inv(jac)
            det_j = torch.linalg.det(jac)
            if torch.any(det_j <= 0):
                raise ValueError("Quad mesh contains an element with non-positive Jacobian.")
            b_all.append(torch.einsum("ij,qjk->qik", b_nat, jac_inv))
            det_all.append(det_j)
    return [torch.stack(b_all, dim=1), torch.stack(det_all, dim=1)]


def le_gauss_2d(u, n_elem, conn, elem_info, eps_p, peeq, alpha, output):
    b_physical, det_j = elem_info
    u = u.transpose(0, 1)
    u_nodes = torch.stack([u[:, conn[:, i]] for i in range(4)])

    n_gauss = b_physical.shape[1]
    strains = []
    for g in range(n_gauss):
        b_g = b_physical[:, g, :, :]
        dux = torch.einsum("ij,jil->jl", u_nodes[:, 0, :], b_g)
        duy = torch.einsum("ij,jil->jl", u_nodes[:, 1, :], b_g)
        strain_g = torch.zeros((n_elem, 4), dtype=u.dtype, device=u.device)
        strain_g[:, 0] = dux[:, 0]
        strain_g[:, 1] = duy[:, 1]
        strain_g[:, 2] = 0.0
        strain_g[:, 3] = 0.5 * (dux[:, 1] + duy[:, 0])
        strains.append(strain_g)
    strain = torch.stack(strains, dim=1)

    peeq_old = peeq.clone()
    alpha_old = alpha.clone()
    strain_flat = strain.reshape(-1, 4)
    eps_p_flat = eps_p.reshape(-1, 4)
    alpha_flat = alpha.reshape(-1, 4)
    peeq_old_flat = peeq_old.reshape(-1)
    eps_p_new, peeq_new, alpha_new, stress = radial_return_2d(
        strain_flat, eps_p_flat, peeq_old_flat, alpha_flat, KINEMATIC
    )
    eps_p_new = eps_p_new.reshape(n_elem, n_gauss, 4)
    peeq_new = peeq_new.reshape(n_elem, n_gauss)
    alpha_new = alpha_new.reshape(n_elem, n_gauss, 4)
    stress = stress.reshape(n_elem, n_gauss, 4)
    strain_e = strain - eps_p_new # 可以有上面的应力转换，我测试过了，这里是剪应变，不是工程应变
    delta_eps_p = eps_p_new - eps_p
    delta_peeq = peeq_new - peeq_old
    hard = 0.5 * (HardeningModulus(peeq_new) + HardeningModulus(peeq_old))

    if not KINEMATIC:
        energy = (
            0.5 * tensor_inner_2d(stress, strain_e)
            + 0.5 * peeq_new * peeq_new * hard
            + tensor_inner_2d(stress, delta_eps_p)
            - peeq_new * hard * delta_peeq
        )
    else:
        delta_alpha = alpha_new - alpha_old
        hard = 2.0 * hard / 3.0
        energy = (
            0.5 * tensor_inner_2d(stress, strain_e)
            + 0.5 * tensor_inner_2d(alpha_new, alpha_new) / hard
            + tensor_inner_2d(stress, delta_eps_p)
            - tensor_inner_2d(alpha_new, delta_alpha) / hard
        )

    if not output:
        return torch.sum(energy * det_j)
    return [strain, stress, eps_p_new, peeq_new, alpha_new]


def convergence_check(values, rel_tol):
    num_check = 10
    if len(values) < 2 * num_check:
        return False
    mean1 = np.mean(values[-2 * num_check:-num_check])
    mean2 = np.mean(values[-num_check:])
    if abs(mean2) < 1e-6:
        print("Loss value converged to abs tol of 1e-6")
        return True
    if abs(mean1 - mean2) / abs(mean2) < rel_tol:
        print("Loss value converged to rel tol of " + str(rel_tol))
        return True
    return False


def checkpoint_path(step):
    return os.path.join(base, "checkpoint_step_{:04d}.pt".format(step))


class DeepMixedMethod:
    def __init__(self, model):
        self.S_Net = model[0].to(dev)
        self.lr = model[1]
        self.applied_disp = 0.0

        global KINEMATIC, FlowStress, HardeningModulus, disp_schedule, rel_tol, step_max
        global LBFGS_Iteration, Num_Newton_itr, EXAMPLE, YM, PR, sig_y0, base, UNIFORM
        KINEMATIC, FlowStress, HardeningModulus, disp_schedule, rel_tol, step_max, LBFGS_Iteration, \
            Num_Newton_itr, EXAMPLE, YM, PR, sig_y0, base, UNIFORM = model[3]

        self.domain = model[2]
        global nodesEn, EleConn, phix, phiy
        nodesEn = self.domain["Energy"].to(dev)
        nodesEn.requires_grad_(True)
        nodesEn.retain_grad()
        EleConn = self.domain["EleConn"].to(dev)
        phix = nodesEn[:, 0] / self.domain["BB"][0]
        phix = phix - torch.min(phix)
        phiy = nodesEn[:, 1] / self.domain["BB"][1]
        phiy = phiy - torch.min(phiy)

    def train_model(self, disp_schedule, ref_file, resume=False, force_rerun=False):
        n_para = sum(np.sum(list(p.shape)) for p in self.S_Net.parameters())
        print("MLP network has ", n_para, " parameters")
        torch.set_printoptions(precision=8)
        if not resume:
            self.S_Net.reset_parameters()

        optimizer = torch.optim.LBFGS(
            self.S_Net.parameters(),
            lr=self.lr,
            max_iter=200,
            line_search_fn="strong_wolfe",
            tolerance_change=1e-8,
            tolerance_grad=1e-8,
        )

        elem_info = prep_b_physical_quad(nodesEn, EleConn, self.domain["nE"])
        n_gauss = elem_info[0].shape[1]
        eps_p = torch.zeros((self.domain["nE"], n_gauss, 4), dtype=nodesEn.dtype, device=dev)
        peeq = torch.zeros((self.domain["nE"], n_gauss), dtype=nodesEn.dtype, device=dev)
        alpha = torch.zeros((self.domain["nE"], n_gauss, 4), dtype=nodesEn.dtype, device=dev)
        start_step = 1
        all_diff = []

        if resume and not force_rerun:
            loaded = self.load_latest_checkpoint()
            if loaded is not None:
                start_step, eps_p, peeq, alpha = loaded
                all_diff = self.load_all_diff()

        start = time.time()
        io_time = 0.0
        for step in range(start_step, step_max + 1):
            self.applied_disp = disp_schedule[step]
            print("Step " + str(step) + " / " + str(step_max) + ", applied disp = " + str(self.applied_disp))
            losses = []
            for epoch in range(LBFGS_Iteration):
                def closure():
                    loss = self.loss_function(self.applied_disp, eps_p, peeq, alpha, elem_info) # eps_p 是塑性应变，peeq是等效塑性应变， elem_info是高斯点信息，包括b矩阵和雅可比行列式。   
                    optimizer.zero_grad()
                    loss.backward(retain_graph=True)
                    losses.append(loss.item())
                    return loss
                optimizer.step(closure)
                if convergence_check(losses, rel_tol[step - 1]):
                    break

            start_io = time.time()
            u_pred = self.getUP(nodesEn, self.applied_disp)
            data = le_gauss_2d(u_pred, self.domain["nE"], EleConn, elem_info, eps_p, peeq, alpha, True)
            all_diff.append(self.save_data(u_pred, data, losses, step, ref_file))
            eps_p = data[2].to(dev).detach()
            peeq = data[3].to(dev).detach()
            alpha = data[4].to(dev).detach()
            io_time += time.time() - start_io

            print("Saving trained model")
            os.makedirs(base, exist_ok=True)
            torch.save(self.S_Net.state_dict(), base + "TrainedModel_Step " + str(step))
            self.save_checkpoint(step, eps_p, peeq, alpha, losses)
            np.save(os.path.join(base, "AllDiff.npy"), np.asarray(all_diff, dtype=object))

        print("simulation time = " + str(time.time() - start - io_time) + "s")
        return all_diff

    def load_all_diff(self):
        path = os.path.join(base, "AllDiff.npy")
        if not os.path.exists(path):
            return []
        try:
            return np.load(path, allow_pickle=True).tolist()
        except Exception:
            return []

    def load_latest_checkpoint(self):
        checkpoints = []
        for name in os.listdir(base):
            if name.startswith("checkpoint_step_") and name.endswith(".pt"):
                try:
                    checkpoints.append((int(name[len("checkpoint_step_"):-len(".pt")]), os.path.join(base, name)))
                except ValueError:
                    pass
        if not checkpoints:
            print("No DEM checkpoint found; starting from step 1.")
            self.S_Net.reset_parameters()
            return None
        step, path = sorted(checkpoints)[-1]
        chk = torch.load(path, map_location=dev, weights_only=False)
        self.S_Net.load_state_dict(chk["model_state"])
        print("Loaded DEM checkpoint: " + path)
        if step >= step_max:
            print("All DEM steps already completed; nothing to rerun.")
            return step_max + 1, chk["eps_p"].to(dev), chk["peeq"].to(dev), chk["alpha"].to(dev)
        return step + 1, chk["eps_p"].to(dev), chk["peeq"].to(dev), chk["alpha"].to(dev)

    def save_checkpoint(self, step, eps_p, peeq, alpha, losses):
        payload = {
            "step": step,
            "applied_disp": float(self.applied_disp),
            "model_state": self.S_Net.state_dict(),
            "eps_p": eps_p.detach().cpu(),
            "peeq": peeq.detach().cpu(),
            "alpha": alpha.detach().cpu(),
            "losses": np.asarray(losses),
            "settings": {
                "step_max": step_max,
                "lbfgs_iterations": LBFGS_Iteration,
                "newton_iterations": Num_Newton_itr,
                "young": YM,
                "poisson": PR,
                "yield_stress": sig_y0,
                "kinematic": KINEMATIC,
            },
        }
        path = checkpoint_path(step)
        torch.save(payload, path)
        torch.save(payload, os.path.join(base, "checkpoint_latest.pt"))

    def getUP(self, nodes, u_applied):
        up = self.S_Net.forward(nodes)
        if EXAMPLE == 1:
            mag = 0.0 if UNIFORM else 0.2
            ux = phix * (1.0 - phix) * phiy * (1.0 - phiy) * up[:, 0] \
                + (phiy + torch.sin(phiy * np.pi * 2.0) * mag) * u_applied
            uy = phix * (1.0 - phix) * phiy * (1.0 - phiy) * up[:, 1]
        else:
            ux = phix * up[:, 0]
            uy = phiy * (1.0 - phiy) * up[:, 1] + phiy * u_applied
        return torch.cat((ux.reshape(-1, 1), uy.reshape(-1, 1)), dim=1)

    def loss_function(self, applied_u, eps_p, peeq, alpha, elem_info):
        u_nodes = self.getUP(nodesEn, applied_u)
        return le_gauss_2d(u_nodes, self.domain["nE"], EleConn, elem_info, eps_p, peeq, alpha, False)

    def save_data(self, u, ip_out, losses, step, ref_file):
        os.makedirs(base, exist_ok=True)
        fn = "Step" + str(step)
        if losses is not None:
            np.save(base + fn + "Training_loss.npy", np.asarray(losses))

        strain, stress, eps_p, peeq, alpha = ip_out
        hydro, dev = decomposition_2d(stress)
        mises_gp = mises_stress_2d(dev)
        strain_cell = torch.mean(strain, dim=1)
        stress_cell = torch.mean(stress, dim=1)
        eps_p_cell = torch.mean(eps_p, dim=1)
        peeq_cell = torch.mean(peeq, dim=1)
        alpha_cell = torch.mean(alpha, dim=1)
        mises_cell = torch.mean(mises_gp, dim=1).unsqueeze(1)

        u_np = u.detach().cpu().numpy()
        points = self.domain["Energy"].detach().cpu().numpy()
        cells = self.domain["EleConn"].detach().cpu().numpy()
        out = {
            "points": points,
            "cells": cells,
            "U": u_np,
            "strain": strain_cell.detach().cpu().numpy(),
            "strain_gp": strain.detach().cpu().numpy(),
            "plastic_strain": eps_p_cell.detach().cpu().numpy(),
            "plastic_strain_gp": eps_p.detach().cpu().numpy(),
            "stress": stress_cell.detach().cpu().numpy(),
            "stress_gp": stress.detach().cpu().numpy(),
            "mises": mises_cell.detach().cpu().numpy(),
            "mises_gp": mises_gp.detach().cpu().numpy(),
            "peeq": peeq_cell.unsqueeze(1).detach().cpu().numpy(),
            "peeq_gp": peeq.detach().cpu().numpy(),
            "alpha": alpha_cell.detach().cpu().numpy(),
            "alpha_gp": alpha.detach().cpu().numpy(),
        }

        diff = self.compare_reference(out, step, ref_file)
        if pv is None:
            np.savez(base + fn + "Results.npz", **out)
            print("pyvista is not installed; wrote " + base + fn + "Results.npz instead of VTK.")
            return diff

        vtk_points = np.column_stack((points, np.zeros(len(points))))
        vtk_cells = np.concatenate([np.full((len(cells), 1), 4, dtype=np.int32), cells], axis=1).ravel()
        grid = pv.UnstructuredGrid(vtk_cells, np.full(len(cells), 9, dtype=np.uint8), vtk_points)
        grid.point_data["Ux"] = u_np[:, 0]
        grid.point_data["Uy"] = u_np[:, 1]
        for idx, name in enumerate(["E11", "E22", "E33", "E12"]):
            grid.cell_data[name] = out["strain"][:, idx]
        for idx, name in enumerate(["S11", "S22", "S33", "S12"]):
            grid.cell_data[name] = out["stress"][:, idx]
        for idx, name in enumerate(["Alpha11", "Alpha22", "Alpha33", "Alpha12"]):
            grid.cell_data[name] = out["alpha"][:, idx]
        grid.cell_data["Mises"] = out["mises"].reshape(-1)
        grid.cell_data["PEEQ"] = out["peeq"].reshape(-1)
        grid.save(base + fn + "Results.vtk")
        return diff

    def compare_reference(self, out, step, ref_file):
        ref_path = None if ref_file is None else base + ref_file + "_Abaqus.npy"
        if ref_path is None or not os.path.exists(ref_path):
            with open(base + "DiffLog", "a") as f:
                f.write("Step " + str(step) + "\nNo reference file found; wrote DEM results only.\n")
            return []

        ref_step = step - 1
        ref = np.load(ref_path)
        diff = []
        for idx, name in enumerate(["Ux", "Uy"]):
            diff.append(np.mean(np.abs(ref[idx][ref_step, :self.domain["nN"]] - out["U"][:, idx])))
        diff.append(np.mean(np.abs(ref[3][ref_step, :self.domain["nE"]] - out["peeq"].reshape(-1))))
        diff.append(np.mean(np.abs(ref[4][ref_step, :self.domain["nE"]] - out["mises"].reshape(-1))))
        with open(base + "DiffLog", "a") as f:
            f.write("Step " + str(step) + "\n")
            for value, name in zip(diff, ["Ux", "Uy", "PEEQ", "SvM"]):
                f.write("Mean error in " + name + " = " + str(value) + "\n")
                print("Mean error in " + name + " = " + str(value))
        return diff
