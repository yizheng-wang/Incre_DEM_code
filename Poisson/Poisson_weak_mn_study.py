import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.autograd import grad


# =========================================================
# basic setup
# =========================================================
torch.manual_seed(2024)
np.random.seed(2024)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device =", device)

base_dir = os.path.dirname(os.path.abspath(__file__))
results_dir = os.path.join(base_dir, "results")
os.makedirs(results_dir, exist_ok=True)

# study configuration
M_VALUES = [1, 2, 3, 4, 5]
N_VALUES = [1, 2, 3, 4, 5]
EPOCHS = 3000
LR = 1e-3
NQ = 20
TIME_BLOCK = 100


# =========================================================
# exact solution and source term
# =========================================================
def u_exact(xy):
    x = xy[:, 0:1]
    y = xy[:, 1:2]
    return torch.sin(torch.pi * x) * torch.sin(torch.pi * y)


def exact_grad(xy):
    x = xy[:, 0:1]
    y = xy[:, 1:2]
    ux = torch.pi * torch.cos(torch.pi * x) * torch.sin(torch.pi * y)
    uy = torch.pi * torch.sin(torch.pi * x) * torch.cos(torch.pi * y)
    return ux, uy


def f_rhs(xy):
    x = xy[:, 0:1]
    y = xy[:, 1:2]
    return 2.0 * (torch.pi ** 2) * torch.sin(torch.pi * x) * torch.sin(torch.pi * y)


# =========================================================
# network
# =========================================================
class MLP(nn.Module):
    def __init__(self, in_dim=2, hidden_dim=50, out_dim=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def u_pred(model, xy):
    x = xy[:, 0:1]
    y = xy[:, 1:2]
    return x * (1.0 - x) * y * (1.0 - y) * model(xy)


# =========================================================
# quadrature and test functions
# =========================================================
def gauss_legendre_2d(nq=20):
    x1d, w1d = np.polynomial.legendre.leggauss(nq)
    x1d = 0.5 * (x1d + 1.0)
    w1d = 0.5 * w1d

    xx, yy = np.meshgrid(x1d, x1d, indexing="ij")
    wx, wy = np.meshgrid(w1d, w1d, indexing="ij")

    pts = np.stack([xx.reshape(-1), yy.reshape(-1)], axis=1).astype(np.float32)
    wts = (wx * wy).reshape(-1, 1).astype(np.float32)

    pts_t = torch.tensor(pts, dtype=torch.float32, device=device, requires_grad=True)
    wts_t = torch.tensor(wts, dtype=torch.float32, device=device)
    return pts_t, wts_t


def test_function(xy, m, n):
    x = xy[:, 0:1]
    y = xy[:, 1:2]
    return torch.sin(m * torch.pi * x) * torch.sin(n * torch.pi * y)


def test_function_grad(xy, m, n):
    x = xy[:, 0:1]
    y = xy[:, 1:2]

    dv_dx = m * torch.pi * torch.cos(m * torch.pi * x) * torch.sin(n * torch.pi * y)
    dv_dy = n * torch.pi * torch.sin(m * torch.pi * x) * torch.cos(n * torch.pi * y)
    return dv_dx, dv_dy


def vpinn_loss(model, xyq, wq, m_max, n_max):
    u = u_pred(model, xyq)
    grad_u = grad(
        u,
        xyq,
        grad_outputs=torch.ones_like(u),
        create_graph=True,
        retain_graph=True,
    )[0]
    ux = grad_u[:, 0:1]
    uy = grad_u[:, 1:2]

    fq = f_rhs(xyq)
    terms = []
    for m in range(1, m_max + 1):
        for n in range(1, n_max + 1):
            v_mn = test_function(xyq, m, n)
            dv_dx, dv_dy = test_function_grad(xyq, m, n)
            lhs = torch.sum(wq * (ux * dv_dx + uy * dv_dy))
            rhs = torch.sum(wq * fq * v_mn)
            terms.append((lhs - rhs) ** 2)
    return torch.stack(terms).sum()


def compute_rel_errors(model, n_eval=81):
    x = np.linspace(0.0, 1.0, n_eval, dtype=np.float32)
    y = np.linspace(0.0, 1.0, n_eval, dtype=np.float32)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    xy = np.stack([xx.reshape(-1), yy.reshape(-1)], axis=1).astype(np.float32)
    xy_t = torch.tensor(xy, dtype=torch.float32, device=device, requires_grad=True)

    u_num = u_pred(model, xy_t)
    grad_u = grad(
        u_num,
        xy_t,
        grad_outputs=torch.ones_like(u_num),
        create_graph=False,
        retain_graph=False,
    )[0]
    ux_num = grad_u[:, 0:1]
    uy_num = grad_u[:, 1:2]

    u_ex = u_exact(xy_t).detach()
    ux_ex, uy_ex = exact_grad(xy_t)

    eps = 1e-12
    l2_num = torch.mean((u_num.detach() - u_ex) ** 2)
    l2_den = torch.mean(u_ex ** 2) + eps
    rel_l2 = torch.sqrt(l2_num / l2_den).item()

    h1_num = torch.mean(
        (u_num.detach() - u_ex) ** 2 + (ux_num - ux_ex) ** 2 + (uy_num - uy_ex) ** 2
    )
    h1_den = torch.mean(u_ex ** 2 + ux_ex ** 2 + uy_ex ** 2) + eps
    rel_h1 = torch.sqrt(h1_num / h1_den).item()
    return rel_l2, rel_h1


def train_one_case(m_max, n_max):
    model = MLP().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    xyq, wq = gauss_legendre_2d(NQ)

    chunk_times = []
    t_case_start = time.perf_counter()
    t_chunk_start = t_case_start

    for epoch in range(EPOCHS):
        optimizer.zero_grad()
        loss = vpinn_loss(model, xyq, wq, m_max=m_max, n_max=n_max)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % TIME_BLOCK == 0:
            elapsed = time.perf_counter() - t_chunk_start
            chunk_times.append(elapsed)
            t_chunk_start = time.perf_counter()

    total_time = time.perf_counter() - t_case_start
    avg_time_per_100 = float(np.mean(chunk_times)) if chunk_times else np.nan

    rel_l2, rel_h1 = compute_rel_errors(model, n_eval=101)
    return rel_l2, rel_h1, total_time, avg_time_per_100, chunk_times


def main():
    l2_matrix = np.zeros((len(M_VALUES), len(N_VALUES)), dtype=np.float64)
    h1_matrix = np.zeros((len(M_VALUES), len(N_VALUES)), dtype=np.float64)
    time_per100_matrix = np.zeros((len(M_VALUES), len(N_VALUES)), dtype=np.float64)
    total_time_matrix = np.zeros((len(M_VALUES), len(N_VALUES)), dtype=np.float64)
    diag_time_per100 = np.zeros(len(M_VALUES), dtype=np.float64)

    rows = []

    for i, m_val in enumerate(M_VALUES):
        for j, n_val in enumerate(N_VALUES):
            print(f"\ntraining case m_max={m_val}, n_max={n_val} ...")
            rel_l2, rel_h1, total_t, avg_t100, chunk_times = train_one_case(m_val, n_val)

            l2_matrix[i, j] = rel_l2
            h1_matrix[i, j] = rel_h1
            time_per100_matrix[i, j] = avg_t100
            total_time_matrix[i, j] = total_t

            if m_val == n_val:
                diag_idx = M_VALUES.index(m_val)
                diag_time_per100[diag_idx] = avg_t100

            rows.append(
                {
                    "m_max": m_val,
                    "n_max": n_val,
                    "epochs": EPOCHS,
                    "rel_l2_final": rel_l2,
                    "rel_h1_final": rel_h1,
                    "total_time_s": total_t,
                    "avg_time_per_100_epoch_s": avg_t100,
                    "chunk_times_s": ";".join([f"{v:.6f}" for v in chunk_times]),
                }
            )

            print(
                f"done m={m_val}, n={n_val} | "
                f"L2={rel_l2:.3e} | H1={rel_h1:.3e} | "
                f"time/100ep={avg_t100:.3f}s | total={total_t:.2f}s"
            )

    np.savez(
        os.path.join(results_dir, "weak_mn_study_results.npz"),
        m_values=np.asarray(M_VALUES, dtype=np.int32),
        n_values=np.asarray(N_VALUES, dtype=np.int32),
        epochs=np.asarray([EPOCHS], dtype=np.int32),
        l2_matrix=l2_matrix,
        h1_matrix=h1_matrix,
        time_per100_matrix=time_per100_matrix,
        total_time_matrix=total_time_matrix,
        diag_time_per100=diag_time_per100,
    )

    csv_path = os.path.join(results_dir, "weak_mn_study_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\nsaved:")
    print(os.path.join(results_dir, "weak_mn_study_results.npz"))
    print(csv_path)


if __name__ == "__main__":
    main()
