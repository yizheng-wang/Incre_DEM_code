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

model_path = os.path.join(results_dir, "strong_model.pth")
history_path = os.path.join(results_dir, "strong_history.npz")
force_retrain = False


# =========================================================
# exact solution and source term
# PDE (strong form):
#   -Δu = f,  (x,y) in (0,1)^2
#   u = 0 on boundary
# exact: u = sin(πx) sin(πy)
# f = 2π² sin(πx) sin(πy)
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
# hard BC: u = x(1-x)y(1-y) * NN(x,y)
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
# sample collocation points (interior) and boundary points
# =========================================================
def sample_points(n_interior=1000, n_boundary=200):
    # interior: random in (0,1)^2
    xy_int = np.random.rand(n_interior, 2).astype(np.float32)
    xy_int_t = torch.tensor(xy_int, dtype=torch.float32, device=device, requires_grad=True)

    # boundary: 4 edges
    n_b = n_boundary // 4
    b_bot = np.stack([np.linspace(0, 1, n_b), np.zeros(n_b)], axis=1)
    b_top = np.stack([np.linspace(0, 1, n_b), np.ones(n_b)], axis=1)
    b_left = np.stack([np.zeros(n_b), np.linspace(0, 1, n_b)], axis=1)
    b_right = np.stack([np.ones(n_b), np.linspace(0, 1, n_b)], axis=1)
    xy_bd = np.vstack([b_bot, b_top, b_left, b_right]).astype(np.float32)
    xy_bd_t = torch.tensor(xy_bd, dtype=torch.float32, device=device, requires_grad=True)

    return xy_int_t, xy_bd_t


# =========================================================
# strong form loss: -Δu = f
# residual = Δu + f = 0
# =========================================================
def compute_laplacian(u, xy):
    grad_u = grad(
        u, xy,
        grad_outputs=torch.ones_like(u),
        create_graph=True,
        retain_graph=True
    )[0]
    ux = grad_u[:, 0:1]
    uy = grad_u[:, 1:2]

    uxx = grad(
        ux, xy,
        grad_outputs=torch.ones_like(ux),
        create_graph=True,
        retain_graph=True
    )[0][:, 0:1]
    uyy = grad(
        uy, xy,
        grad_outputs=torch.ones_like(uy),
        create_graph=True,
        retain_graph=True
    )[0][:, 1:2]

    return uxx + uyy


def strong_loss(n_interior=1000, n_boundary=200):
    xy_int, xy_bd = sample_points(n_interior, n_boundary)

    # PDE residual: Δu + f = 0
    u_int = u_pred(xy_int)
    lap_u = compute_laplacian(u_int, xy_int)
    f_int = f_rhs(xy_int)
    residual_pde = lap_u + f_int
    loss_pde = torch.mean(residual_pde ** 2)

    # BC residual: u = 0 on boundary (with hard BC, should be ~0; optional)
    u_bd = u_pred(xy_bd)
    loss_bc = torch.mean(u_bd ** 2)

    loss = loss_pde + loss_bc
    return loss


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
    h1_den = torch.mean( ux_ex ** 2 + uy_ex ** 2) + eps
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
lr_initial = 1e-3
lr_decay_step = 10000
lr_decay_factor = 0.1
optimizer = torch.optim.Adam(model.parameters(), lr=lr_initial)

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
    print("loaded saved strong model and history.")
else:
    for epoch in range(epochs):
        if epoch > 0 and epoch % lr_decay_step == 0:
            for param_group in optimizer.param_groups:
                param_group["lr"] *= lr_decay_factor
            current_lr = optimizer.param_groups[0]["lr"]
            print(
                f"learning rate decayed at epoch {epoch}: "
                f"current lr = {current_lr:.1e}"
            )

        optimizer.zero_grad()
        loss = strong_loss(n_interior=100, n_boundary=20)
        loss.backward()
        optimizer.step()

        rel_l2, rel_h1 = compute_rel_errors(n_eval=81)
        loss_history.append(loss.item())
        l2_history.append(rel_l2)
        h1_history.append(rel_h1)

        if epoch % 200 == 0:
            print(
                f"epoch {epoch:5d} | "
                f"loss = {loss.item():.6e} | "
                f"L2 = {rel_l2:.3e} | H1 = {rel_h1:.3e}"
            )

    torch.save({"model_state_dict": model.state_dict()}, model_path)
    np.savez(
        history_path,
        loss=np.asarray(loss_history, dtype=np.float64),
        l2=np.asarray(l2_history, dtype=np.float64),
        h1=np.asarray(h1_history, dtype=np.float64),
    )
    print("saved strong model and history.")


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
plt.title("Strong form PINN solution")
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "strong_solution.png"), dpi=300)
plt.close()

plt.figure(figsize=(6, 5))
plt.contourf(xx, yy, u_ex, levels=50, cmap="jet")
plt.colorbar()
plt.xlabel("x")
plt.ylabel("y")
plt.title("Exact solution")
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "strong_exact.png"), dpi=300)
plt.close()

plt.figure(figsize=(6, 5))
plt.contourf(xx, yy, np.abs(u_num - u_ex), levels=50, cmap="jet")
plt.colorbar()
plt.xlabel("x")
plt.ylabel("y")
plt.title("Absolute error")
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "strong_abs_error.png"), dpi=300)
plt.close()

plt.figure(figsize=(6, 4))
plt.semilogy(loss_history)
plt.xlabel("epoch")
plt.ylabel("loss")
plt.title("Training loss (strong form)")
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "strong_training_loss.png"), dpi=300)
plt.close()

plt.figure(figsize=(6, 4))
plt.semilogy(l2_history)
plt.xlabel("epoch")
plt.ylabel("relative L2 error")
plt.title("Strong form relative L2 error")
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "strong_l2_history.png"), dpi=300)
plt.close()

plt.figure(figsize=(6, 4))
plt.semilogy(h1_history)
plt.xlabel("epoch")
plt.ylabel("relative H1 error")
plt.title("Strong form relative H1 error")
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "strong_h1_history.png"), dpi=300)
plt.close()
