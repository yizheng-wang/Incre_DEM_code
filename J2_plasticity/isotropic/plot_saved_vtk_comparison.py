import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import meshio
import numpy as np


DEFAULT_STEPS = [10, 20, 30, 40]


def quads_to_tris(quads):
    tris = np.empty((2 * len(quads), 3), dtype=int)
    tris[0::2] = quads[:, [0, 1, 2]]
    tris[1::2] = quads[:, [0, 2, 3]]
    owners = np.repeat(np.arange(len(quads)), 2)
    return tris, owners


def cell_field(mesh, name):
    return np.asarray(mesh.cell_data[name][0]).reshape(-1)


def plot_field(ax, triang, owners, values, title, nodal, vmin, vmax):
    if nodal:
        image = ax.tripcolor(triang, values, shading="gouraud", cmap="viridis", vmin=vmin, vmax=vmax)
    else:
        image = ax.tripcolor(
            triang,
            facecolors=values[owners],
            shading="flat",
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
        )
    ax.triplot(triang, color="k", linewidth=0.08, alpha=0.18)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=14)
    return image


def plot(args):
    fem = meshio.read(args.fem)
    dem = meshio.read(args.dem)
    fem_quads = fem.cells_dict["quad"]
    dem_quads = dem.cells_dict["quad"]
    if fem.points.shape != dem.points.shape or not np.array_equal(fem_quads, dem_quads):
        raise ValueError("FEM and DEM meshes do not match.")

    points = fem.points[:, :2]
    tris, owners = quads_to_tris(fem_quads)
    triang = mtri.Triangulation(points[:, 0], points[:, 1], tris)
    fem_u = np.column_stack((fem.point_data["Ux"], fem.point_data["Uy"]))
    dem_u = np.column_stack((dem.point_data["Ux"], dem.point_data["Uy"]))
    fields = [
        ("displacement |U|", np.linalg.norm(fem_u, axis=1), np.linalg.norm(dem_u, axis=1), True),
        ("Mises stress", cell_field(fem, "Mises"), cell_field(dem, "Mises"), False),
        ("equivalent plastic strain", cell_field(fem, "PEEQ"), cell_field(dem, "PEEQ"), False),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(11.2, 7.4), constrained_layout=True)
    for col, (name, fem_values, dem_values, nodal) in enumerate(fields):
        vmin = min(float(np.min(fem_values)), float(np.min(dem_values)))
        vmax = max(float(np.max(fem_values)), float(np.max(dem_values)))
        image = plot_field(axes[0, col], triang, owners, fem_values, "FEM " + name, nodal, vmin, vmax)
        plot_field(axes[1, col], triang, owners, dem_values, "DEM " + name, nodal, vmin, vmax)
        cbar = fig.colorbar(image, ax=axes[:, col], shrink=0.84, location="right")
        cbar.ax.tick_params(labelsize=18)

    fig.suptitle(
        "2D plate with hole: FEM vs DEM, step {}, applied disp = {}".format(args.step, args.applied_disp),
        fontsize=18,
    )
    os.makedirs(args.outdir, exist_ok=True)
    output = os.path.join(args.outdir, "saved_step{}_fem_dem_clouds.png".format(args.step))
    fig.savefig(output, dpi=args.dpi)
    plt.close(fig)
    print(output)


def default_schedule():
    points = [0.0]
    for start, end in [(0.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 0.0)]:
        points.extend(np.linspace(start, end, 11)[1:].tolist())
    return points


def plot_load_history(outdir, dpi):
    schedule = default_schedule()
    time = np.arange(len(schedule)) * 0.1
    fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    ax.plot(time, schedule, color="#1565c0", marker="o", markersize=3.5, linewidth=1.7)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("time")
    ax.set_ylabel("applied displacement")
    ax.set_title("Loading history: dt = 0.1, total time = 4.0")
    ax.set_xlim(0.0, 4.0)
    ax.set_xticks(np.arange(0.0, 4.01, 0.5))
    ax.grid(True, alpha=0.25)
    os.makedirs(outdir, exist_ok=True)
    output = os.path.join(outdir, "loading_history_40_steps.png")
    fig.savefig(output, dpi=dpi)
    plt.close(fig)
    print(output)


def plot_saved_steps(args):
    os.makedirs(args.outdir, exist_ok=True)
    schedule = default_schedule()
    for step in args.steps:
        args.step = step
        args.applied_disp = schedule[step]
        args.fem = os.path.join(args.fem_dir, "FEM_Step{}Results.vtk".format(step))
        args.dem = os.path.join(args.dem_dir, "Step{}Results.vtk".format(step))
        plot(args)
    plot_load_history(args.outdir, args.dpi)


def parse_args():
    parser = argparse.ArgumentParser(description="Plot saved FEM and DEM VTK field comparisons.")
    parser.add_argument("--steps", type=int, nargs="+", default=DEFAULT_STEPS)
    parser.add_argument("--fem-dir", default="./Example2_FEM_Check")
    parser.add_argument("--dem-dir", default="./Example2")
    parser.add_argument("--outdir", default="./figures/final_100x100")
    parser.add_argument("--dpi", type=int, default=180)
    return parser.parse_args()


if __name__ == "__main__":
    plot_saved_steps(parse_args())
