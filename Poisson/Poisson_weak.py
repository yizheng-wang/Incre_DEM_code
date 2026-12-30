import numpy as np
import torch
import torch.nn as nn
from torch.autograd import grad
import matplotlib.pyplot as plt
import os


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

model_path = os.path.join(results_dir, "weak_model.pth")
history_path = os.path.join(results_dir, "weak_history.npz")
force_retrain = False


# =========================================================
# exact solution and source term
# PDE:
#   -Δu = 2π² sin(πx) sin(πy),  (x,y) in (0,1)^2
#   u = 0 on boundary
# exact:
#   u = sin(πx) sin(πy)
# =========================================================
def u_exact(xy):
    x = xy[:, 0:1]
    y = xy[:, 1:2]
    return torch.sin(torch.pi * x) * torch.sin(torch.pi * y)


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


model = MLP().to(device)


# =========================================================
# hard BC
# u = x(1-x)y(1-y) * NN(x,y)
# so automatically u=0 on boundary
# =========================================================
def u_pred(xy):
    x = xy[:, 0:1]
    y = xy[:, 1:2]
    return x * (1.0 - x) * y * (1.0 - y) * model(xy)


def exact_grad(xy):
    x = xy[:, 0:1]
    y = xy[:, 1:2]
    ux = torch.pi * torch.cos(torch.pi * x) * torch.sin(torch.pi * y)
    uy = torch.pi * torch.sin(torch.pi * x) * torch.cos(torch.pi * y)
    return ux, uy


# =========================================================
# 2D Gauss-Legendre quadrature on [0,1]^2
# =========================================================
def gauss_legendre_2d(nq=20):
    x1d, w1d = np.polynomial.legendre.leggauss(nq)   # [-1,1]
    x1d = 0.5 * (x1d + 1.0)                          # [0,1]
    w1d = 0.5 * w1d

    xx, yy = np.meshgrid(x1d, x1d, indexing="ij")
    wx, wy = np.meshgrid(w1d, w1d, indexing="ij")

    pts = np.stack([xx.reshape(-1), yy.reshape(-1)], axis=1).astype(np.float32)
    wts = (wx * wy).reshape(-1, 1).astype(np.float32)

    pts_t = torch.tensor(pts, dtype=torch.float32, device=device, requires_grad=True)
    wts_t = torch.tensor(wts, dtype=torch.float32, device=device)
    return pts_t, wts_t


# =========================================================
# test functions
# v_mn = sin(mπx) sin(nπy)
# =========================================================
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


# =========================================================
# VPINN loss
# weak form:
#   ∫ grad(u)·grad(v) dΩ = ∫ f v dΩ
# =========================================================
def vpinn_loss(n_test_x=4, n_test_y=4, nq=20):
    xyq, wq = gauss_legendre_2d(nq)

    u = u_pred(xyq)
    grad_u = grad(
        u,
        xyq,
        grad_outputs=torch.ones_like(u),
        create_graph=True,
        retain_graph=True
    )[0]

    ux = grad_u[:, 0:1]
    uy = grad_u[:, 1:2]

    fq = f_rhs(xyq)

    loss_terms = []
    residuals = []

    for m in range(1, n_test_x + 1):
        for n in range(1, n_test_y + 1):
            v_mn = test_function(xyq, m, n)
            dv_dx, dv_dy = test_function_grad(xyq, m, n)

            lhs = torch.sum(wq * (ux * dv_dx + uy * dv_dy))
            rhs = torch.sum(wq * fq * v_mn)

            r_mn = lhs - rhs
            loss_terms.append(r_mn ** 2)
            residuals.append(r_mn.detach().cpu().item())

    loss = torch.stack(loss_terms).sum()
    return loss, residuals


def compute_rel_errors(n_eval=81):
    x = np.linspace(0.0, 1.0, n_eval, dtype=np.float32)
    y = np.linspace(0.0, 1.0, n_eval, dtype=np.float32)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    xy = np.stack([xx.reshape(-1), yy.reshape(-1)], axis=1).astype(np.float32)
    xy_t = torch.tensor(xy, dtype=torch.float32, device=device, requires_grad=True)

    u_num = u_pred(xy_t)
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
        (ux_num - ux_ex) ** 2 + (uy_num - uy_ex) ** 2
    )
    h1_den = torch.mean(ux_ex ** 2 + uy_ex ** 2) + eps
    rel_h1 = torch.sqrt(h1_num / h1_den).item()

    return rel_l2, rel_h1


def evaluate_solution_on_grid(n_plot=101):
    x = np.linspace(0.0, 1.0, n_plot)
    y = np.linspace(0.0, 1.0, n_plot)
    xx, yy = np.meshgrid(x, y, indexing="ij")

    xy_plot = np.stack([xx.reshape(-1), yy.reshape(-1)], axis=1).astype(np.float32)
    xy_plot_t = torch.tensor(xy_plot, dtype=torch.float32, device=device)

    with torch.no_grad():
        u_num = u_pred(xy_plot_t).cpu().numpy().reshape(n_plot, n_plot)
        u_ex = u_exact(xy_plot_t).cpu().numpy().reshape(n_plot, n_plot)

    return xx, yy, u_num, u_ex


# =========================================================
# training
# =========================================================
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

epochs = 10000
loss_history = []
l2_history = []
h1_history = []

if (not force_retrain) and os.path.exists(model_path) and os.path.exists(history_path):
    ckpt = torch.load(model_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    hist = np.load(history_path)
    loss_history = hist["loss"].tolist()
    l2_history = hist["l2"].tolist()
    h1_history = hist["h1"].tolist()
    print("loaded saved weak model and history.")
else:
    for epoch in range(epochs):
        optimizer.zero_grad()
        loss, residuals = vpinn_loss(n_test_x=5, n_test_y=5, nq=80)
        loss.backward()
        optimizer.step()

        rel_l2, rel_h1 = compute_rel_errors(n_eval=81)
        loss_history.append(loss.item())
        l2_history.append(rel_l2)
        h1_history.append(rel_h1)

        if epoch % 200 == 0:
            mean_res = np.mean(np.abs(residuals))
            max_res = np.max(np.abs(residuals))
            print(
                f"epoch {epoch:5d} | "
                f"loss = {loss.item():.6e} | "
                f"mean|R| = {mean_res:.3e} | "
                f"max|R| = {max_res:.3e} | "
                f"L2 = {rel_l2:.3e} | H1 = {rel_h1:.3e}"
            )

    torch.save({"model_state_dict": model.state_dict()}, model_path)
    np.savez(
        history_path,
        loss=np.asarray(loss_history, dtype=np.float64),
        l2=np.asarray(l2_history, dtype=np.float64),
        h1=np.asarray(h1_history, dtype=np.float64),
    )
    print("saved weak model and history.")


# =========================================================
# evaluation on a grid
# =========================================================
xx, yy, u_num, u_ex = evaluate_solution_on_grid(n_plot=101)
rel_l2, rel_h1 = compute_rel_errors(n_eval=101)
print(f"\nrelative L2 error = {rel_l2:.6e}")
print(f"relative H1 error = {rel_h1:.6e}")


# =========================================================
# plotting
# =========================================================
plt.figure(figsize=(6, 5))
plt.contourf(xx, yy, u_num, levels=50, cmap="jet")
plt.colorbar()
plt.xlabel("x")
plt.ylabel("y")
plt.title("VPINN solution")
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "weak_solution.png"), dpi=300)
plt.close()

plt.figure(figsize=(6, 5))
plt.contourf(xx, yy, u_ex, levels=50, cmap="jet")
plt.colorbar()
plt.xlabel("x")
plt.ylabel("y")
plt.title("Exact solution")
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "weak_exact.png"), dpi=300)
plt.close()

plt.figure(figsize=(6, 5))
plt.contourf(xx, yy, np.abs(u_num - u_ex), levels=50, cmap="jet")
plt.colorbar()
plt.xlabel("x")
plt.ylabel("y")
plt.title("Absolute error")
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "weak_abs_error.png"), dpi=300)
plt.close()

plt.figure(figsize=(6, 4))
plt.semilogy(loss_history)
plt.xlabel("epoch")
plt.ylabel("loss")
plt.title("Training loss")
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "weak_training_loss.png"), dpi=300)
plt.close()

plt.figure(figsize=(6, 4))
plt.semilogy(l2_history)
plt.xlabel("epoch")
plt.ylabel("relative L2 error")
plt.title("Weak form relative L2 error")
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "weak_l2_history.png"), dpi=300)
plt.close()

plt.figure(figsize=(6, 4))
plt.semilogy(h1_history)
plt.xlabel("epoch")
plt.ylabel("relative H1 error")
plt.title("Weak form relative H1 error")
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "weak_h1_history.png"), dpi=300)
plt.close()