import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn


base_dir = os.path.dirname(os.path.abspath(__file__))
results_dir = os.path.join(base_dir, "results")
os.makedirs(results_dir, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

history_files = {
    "Strong form": os.path.join(results_dir, "strong_history.npz"),
    "Weak form": os.path.join(results_dir, "weak_history.npz"),
    "Energy form": os.path.join(results_dir, "energy_history.npz"),
}

model_files = {
    "Strong form": os.path.join(results_dir, "strong_model.pth"),
    "Weak form": os.path.join(results_dir, "weak_model.pth"),
    "Energy form": os.path.join(results_dir, "energy_model.pth"),
}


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


def u_exact(xy):
    x = xy[:, 0:1]
    y = xy[:, 1:2]
    return torch.sin(torch.pi * x) * torch.sin(torch.pi * y)


def u_pred(model, xy):
    x = xy[:, 0:1]
    y = xy[:, 1:2]
    return x * (1.0 - x) * y * (1.0 - y) * model(xy)


def eval_model(model_path, n_plot=101):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"missing model file: {model_path}")

    model = MLP().to(device)
    ckpt = torch.load(model_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    x = np.linspace(0.0, 1.0, n_plot)
    y = np.linspace(0.0, 1.0, n_plot)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    xy_plot = np.stack([xx.reshape(-1), yy.reshape(-1)], axis=1).astype(np.float32)
    xy_plot_t = torch.tensor(xy_plot, dtype=torch.float32, device=device)

    with torch.no_grad():
        u_num = u_pred(model, xy_plot_t).cpu().numpy().reshape(n_plot, n_plot)
        u_ex = u_exact(xy_plot_t).cpu().numpy().reshape(n_plot, n_plot)

    return xx, yy, u_num, u_ex


histories = {}
for method_name, history_path in history_files.items():
    if not os.path.exists(history_path):
        raise FileNotFoundError(
            f"missing history file for {method_name}: {history_path}\n"
            "run the corresponding Poisson script first."
        )
    data = np.load(history_path)
    histories[method_name] = {
        "l2": data["l2"],
        "h1": data["h1"],
    }

print("final-epoch errors:")
for method_name, hist in histories.items():
    final_l2 = float(hist["l2"][-1])
    final_h1 = float(hist["h1"][-1])
    print(f"{method_name:>11s} | L2 = {final_l2:.6e} | H1 = {final_h1:.6e}")

plt.figure(figsize=(8.5, 5))
for method_name, hist in histories.items():
    plt.semilogy(hist["l2"], linewidth=2.0, label=method_name)
plt.xlabel("epoch", fontsize=18)
plt.ylabel("relative L2 error", fontsize=18)
plt.xticks(fontsize=16)
plt.yticks(fontsize=16)
# plt.title(f"L2 error")
plt.legend(fontsize=20)
plt.grid(True, which="both", linestyle="--", linewidth=0.5)
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "comparison_l2_three_methods.png"), dpi=300)
plt.close()

plt.figure(figsize=(8.5, 5))
for method_name, hist in histories.items():
    plt.semilogy(hist["h1"], linewidth=2.0, label=method_name)
plt.xlabel("epoch", fontsize=18)
plt.ylabel("relative H1 error", fontsize=18)
plt.xticks(fontsize=16)
plt.yticks(fontsize=16)
# plt.title(f"H1 error")
plt.legend(fontsize=20)
plt.grid(True, which="both", linestyle="--", linewidth=0.5)
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "comparison_h1_three_methods.png"), dpi=300)
plt.close()

solutions = {}
for method_name, model_path in model_files.items():
    xx, yy, u_num, u_ex = eval_model(model_path, n_plot=101)
    solutions[method_name] = {
        "xx": xx,
        "yy": yy,
        "u_num": u_num,
        "u_ex": u_ex,
        "err": np.abs(u_num - u_ex),
    }

vmin_u = min(np.min(item["u_num"]) for item in solutions.values())
vmax_u = max(np.max(item["u_num"]) for item in solutions.values())
vmax_err = max(np.max(item["err"]) for item in solutions.values())

for method_name, data in solutions.items():
    method_tag = method_name.lower().replace(" ", "_")
    fig, ax = plt.subplots(figsize=(6, 5))
    cntr = ax.contourf(
        data["xx"], data["yy"], data["u_num"], levels=50, cmap="jet", vmin=vmin_u, vmax=vmax_u
    )
    ax.tick_params(axis="both", labelsize=14)
    # ax.set_title(f"{method_name} prediction")
    # ax.set_xlabel("x")
    # ax.set_ylabel("y")
    cbar = fig.colorbar(cntr, ax=ax, label="")
    cbar.ax.tick_params(labelsize=14)
    fig.tight_layout()
    fig.savefig(
        os.path.join(results_dir, f"comparison_prediction_contour_{method_tag}.png"),
        dpi=300,
    )
    plt.close(fig)

for method_name, data in solutions.items():
    method_tag = method_name.lower().replace(" ", "_")
    fig, ax = plt.subplots(figsize=(6, 5))
    data = solutions[method_name]
    cntr = ax.contourf(
        data["xx"], data["yy"], data["err"], levels=50, cmap="jet", vmin=0.0, vmax=vmax_err
    )
    ax.tick_params(axis="both", labelsize=14)
    # ax.set_title(f"{method_name} absolute error")
    # ax.set_xlabel("x")
    # ax.set_ylabel("y")
    cbar = fig.colorbar(cntr, ax=ax, label="")
    cbar.ax.tick_params(labelsize=14)
    fig.tight_layout()
    fig.savefig(
        os.path.join(results_dir, f"comparison_abs_error_contour_{method_tag}.png"),
        dpi=300,
    )
    plt.close(fig)

print("saved:")
print(os.path.join(results_dir, "comparison_l2_three_methods.png"))
print(os.path.join(results_dir, "comparison_h1_three_methods.png"))
for method_name in solutions.keys():
    method_tag = method_name.lower().replace(" ", "_")
    print(os.path.join(results_dir, f"comparison_prediction_contour_{method_tag}.png"))
for method_name in solutions.keys():
    method_tag = method_name.lower().replace(" ", "_")
    print(os.path.join(results_dir, f"comparison_abs_error_contour_{method_tag}.png"))
