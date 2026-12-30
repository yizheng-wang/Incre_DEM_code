import os

import matplotlib.pyplot as plt
import numpy as np


base_dir = os.path.dirname(os.path.abspath(__file__))
results_dir = os.path.join(base_dir, "results")
data_path = os.path.join(results_dir, "weak_mn_study_results.npz")

if not os.path.exists(data_path):
    raise FileNotFoundError(
        f"cannot find study data: {data_path}\n"
        "please run Poisson_weak_mn_study.py first."
    )

data = np.load(data_path)
m_values = data["m_values"]
n_values = data["n_values"]
l2_matrix = data["l2_matrix"]
h1_matrix = data["h1_matrix"]
diag_time_per100 = data["diag_time_per100"]


def draw_heatmap(values, title, cbar_label, save_name):
    plt.figure(figsize=(8, 6))
    im = plt.imshow(values, origin="lower", cmap="jet", aspect="auto")
    cbar = plt.colorbar(im)
    cbar.set_label(cbar_label, fontsize=14)
    cbar.ax.tick_params(labelsize=12)

    plt.xticks(np.arange(len(n_values)), n_values, fontsize=12)
    plt.yticks(np.arange(len(m_values)), m_values, fontsize=12)
    plt.xlabel("N", fontsize=14)
    plt.ylabel("M", fontsize=14)
    plt.title(title, fontsize=14)

    vmin = float(np.min(values))
    vmax = float(np.max(values))
    denom = (vmax - vmin) if (vmax > vmin) else 1.0

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            val = float(values[i, j])
            norm_val = (val - vmin) / denom
            txt_color = "black" if norm_val > 0.6 else "white"
            plt.text(
                j,
                i,
                f"{val:.2e}",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=11,
                fontweight="bold",
                bbox=dict(facecolor="black", alpha=0.25, edgecolor="none", pad=1.5),
            )

    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, save_name), dpi=300)
    plt.close()


# 1) L2 heatmap
draw_heatmap(
    l2_matrix,
    "Weak form final relative L2 error (m_max, n_max)",
    "relative L2 error",
    "weak_mn_l2_heatmap.png",
)

# 2) H1 heatmap
draw_heatmap(
    h1_matrix,
    "Weak form final relative H1 error (m_max, n_max)",
    "relative H1 error",
    "weak_mn_h1_heatmap.png",
)

# 3) diagonal timing: m=n=1..5
plt.figure(figsize=(7, 5))
plt.plot(m_values, diag_time_per100, marker="o", linewidth=2)
plt.xticks(m_values)
plt.xlabel("M = N")
plt.ylabel("time per 100 epochs (s)")
plt.title("Weak form training cost vs test-function order")
plt.grid(True, linestyle="--", linewidth=0.6)
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "weak_mn_time_per100_diag.png"), dpi=300)
plt.close()

print("saved:")
print(os.path.join(results_dir, "weak_mn_l2_heatmap.png"))
print(os.path.join(results_dir, "weak_mn_h1_heatmap.png"))
print(os.path.join(results_dir, "weak_mn_time_per100_diag.png"))
