import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# 定义文件夹路径和文件名
folders = [ "DEM", "PINNs"]
base_path = Path(__file__).resolve().parent / "results"
files = ["U_mag_loss_array.npy", "Mise_loss_array.npy"]
labels = ["U_mag_loss_array", "Mise_loss_array"]

# 定义颜色和标记样式（不包括红色）
colors = ['blue', 'green', 'orange', 'purple', 'cyan', 'magenta']
markers = ['o', 's', 'D', '^', 'v', '*']

# 定义一个函数来读取数据
def load_data(folder, filename):
    path = os.path.join(base_path, folder, filename)
    return np.load(path) if os.path.exists(path) else None

# 比较并绘制图像
def plot_loss_comparison(filenames, title, y_label):
    plt.figure(figsize=(14, 8))
    for filename, color, marker, folder in zip(filenames, colors, markers, folders):
        data = load_data(folder, filename)
        if data is not None:
            metric_name = os.path.splitext(filename)[0]
            print(f"{folder} final relative error ({metric_name}): {float(data[-1]):.6e}")
            plt.plot(data, label=folder, color=color, marker=marker, linestyle='-', markersize=6)
        else:
            print(f"{folder} missing file: {filename}")
    if not plt.gca().lines:
        plt.close()
        raise SystemExit("Run the plate solvers with Abaqus field data before plotting errors.")
    plt.xlabel('Epoch', fontsize=20)
    plt.ylabel('Relative Error', fontsize=20)
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    plt.yscale('log')  # y轴使用对数刻度
    plt.title(title, fontsize=25)
    plt.legend(fontsize=30)
    plt.grid(True, which="both", ls="--")
    plt.savefig(base_path / (title + ".png"), dpi=100)
    plt.show()

# 绘制U_mag_loss_array和Mise_loss_array的比较图
plot_loss_comparison(["U_mag_loss_array.npy"] * len(folders), "Comparison of U_mag_loss_array", "U_mag_loss (log scale)")
plot_loss_comparison(["Mise_loss_array.npy"] * len(folders), "Comparison of Mise_loss_array", "Mise_loss (log scale)")
