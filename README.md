# Beyond Residuals

**Energy based solutions of partial differential equations using scientific machine learning**<br>
Timon Rabczuk and Yizheng Wang · 2026

[arXiv:2609.08239](https://arxiv.org/abs/2609.08239) · [Full paper (PDF)](https://arxiv.org/pdf/2609.08239) · [Key results](#key-results) · [Run the examples](#run-the-examples) · [Citation](#citation)

These PyTorch examples compare three ways to solve partial differential equations with neural networks. They cover the Poisson equation, linear elasticity, hyperelasticity and history-dependent plasticity from Sections 5.1–5.3 and 6.1 of the paper.

In the [Poisson example](Poisson/), a physics-informed neural network (PINN) minimizes the equation residual at individual points. A variational PINN (VPINN) tests the residual against a set of functions. The **Deep Energy Method (DEM)** minimizes the energy of a trial solution that satisfies the boundary conditions. On the unit square, the [energy solver](Poisson/Poisson_energy.py) evaluates this functional using only first spatial derivatives.

$$
\Pi(u_\theta) = \int_{[0,1]^2} \left(\tfrac{1}{2}\lVert\nabla u_\theta\rVert^2 - f u_\theta\right)\,\mathrm{d}x\,\mathrm{d}y.
$$

Here $f$ is the source term. The trial solution $u_\theta(x,y) = x(1-x)y(1-y)N_\theta(x,y)$ vanishes on all four edges for any network output $N_\theta$.

For [J₂ plasticity](J2_plasticity/), the network predicts displacement at each load step. The solver minimizes an incremental potential and carries the updated plastic strain and hardening variables into the next step. This approach applies when the problem admits an energy or incremental potential whose minimum gives the solution.

<details>
<summary>中文简介与主要结果</summary>

本仓库提供论文第 5.1–5.3 节和第 6.1 节的 PyTorch 算例。以 Poisson 方程为例，PINN 在采样点计算方程残差，VPINN 用检验函数构造弱形式残差，深度能量法（DEM）则在满足边界条件的试函数中寻找能量最小的解。对于具有加载历史的 J₂ 塑性问题，DEM 在每个加载步最小化增量势，并将塑性应变等内部变量传递到下一步。

在带孔板算例中，DEM 的相对 L² 误差为 0.154%，PINN 为 0.890%，每 1,000 轮训练分别耗时 17.62 秒和 92.68 秒。在两种硬化模型的第 10、20、30 步，DEM 相对有限元解的等效塑性应变误差均低于 0.7%，但总计算时间更长。

</details>

## Key results

### Poisson equation and elastic plate

The paper reports the following relative errors and training times in [Table 1](https://arxiv.org/pdf/2609.08239#page=50) and [Table 2](https://arxiv.org/pdf/2609.08239#page=54). Each comparison uses the same network architecture across methods. The time column measures **1,000 epochs**. The errors are final values.

| Problem | Method | Relative L² error | Relative H¹ error | Seconds per 1,000 epochs |
| --- | --- | ---: | ---: | ---: |
| Poisson | PINN | 0.00054 | **0.00076** | 14.54 |
| Poisson | VPINN | 0.0031 | 0.018 | 37.40 |
| Poisson | DEM | **0.00014** | 0.00098 | **8.17** |
| Plate with a central hole | PINN | 0.00890 | 0.0189 | 92.68 |
| Plate with a central hole | DEM | **0.00154** | **0.0115** | **17.62** |

For Poisson, DEM gave the lowest L² error and PINN gave the lowest H¹ error. For the plate, DEM reduced the L² error by **82.7%** relative to PINN and used about **one fifth** of the training time per 1,000 epochs.

![Poisson predictions, absolute errors and training histories for PINN, VPINN and DEM](docs/figures/poisson.png)

*Figure 1. The three methods predict similar solution fields. The absolute error maps use different color scales. The bottom plots track relative L² and H¹ errors over 10,000 epochs.*

### Hyperelastic cantilever

For the Neo-Hookean beam, changing how the solver integrates the energy affected the displacement accuracy. Trapezoidal and Simpson quadrature both gave lower L² errors than Monte Carlo integration. Simpson's rule offered little further improvement over the trapezoidal rule. See [Figure 5](https://arxiv.org/pdf/2609.08239#page=56) for the error histories and [Figure 6](https://arxiv.org/pdf/2609.08239#page=57) for displacement and stress profiles.

### Incremental J₂ plasticity

The prescribed displacement follows the cycle **0 → 1 → −1 → 1 → 0** over 40 steps. We compare DEM with the finite element method (FEM). Each entry below is the **largest relative error** for that field across steps 10, 20 and 30, computed from [Table 3](https://arxiv.org/pdf/2609.08239#page=59).

| Hardening law | Horizontal displacement | Vertical displacement | von Mises stress | Equivalent plastic strain |
| --- | ---: | ---: | ---: | ---: |
| Isotropic | 0.1849% | 0.0839% | 0.4382% | 0.6886% |
| Kinematic | 0.0754% | 0.0343% | 0.4160% | 0.6878% |

DEM took longer overall than FEM in these tests. The final unloading step illustrates why the loading history matters. When the prescribed displacement returns to zero, plastic strain remains concentrated around the hole.

![FEM and DEM displacement, von Mises stress and equivalent plastic strain at four stages of cyclic loading](docs/figures/j2-isotropic.png)

*Figure 8. Isotropic hardening at steps 10, 20, 30 and 40. Each panel shows FEM above DEM. [Figure 9](https://arxiv.org/pdf/2609.08239#page=61) shows the corresponding kinematic hardening results, including back stress.*

## Run the examples

Start with the Poisson problem on the unit square. It has an analytic solution, so you can check the predictions without downloading reference data.

```bash
git clone https://github.com/yizheng-wang/Incre_DEM_code.git
cd Incre_DEM_code
python -m pip install torch numpy matplotlib
python run.py --list
python run.py poisson-energy
```

The energy solver uses CUDA when available and otherwise runs on the CPU. It saves the model, error history and plots in `Poisson/results/`. To generate the three-method comparison, run the other two solvers before plotting.

```bash
python run.py poisson-strong
python run.py poisson-weak
python run.py poisson-compare
```

For the mechanics examples, install the additional numerical and visualization packages with `python -m pip install scipy pyevtk pyvista meshio openpyxl`. Run the following cases from the repository root with `python run.py <case>`.

| Paper section | Cases | Reference data and outputs |
| --- | --- | --- |
| [§5.2 · Elastic plate](elasticity_plate/) | `plate-pinn`, `plate-dem`, then `plate-errors` | Training works without Abaqus data. For error plots, set `INCRE_DEM_ABAQUS` to a directory containing `U_mag.npy` and `MISES.npy` in training-point order before running the solvers. |
| [§5.3 · Hyperelastic beam](dem_hyperelasticity/Beam2D/) | `beam-fem`, `beam-all-rules`, then `beam-errors` | Generate the reference with legacy FEniCS (`dolfin`) or set `INCRE_DEM_BEAM_FEM` to an existing `E=1000` reference directory. |
| [§6.1 · J₂ plasticity](J2_plasticity/) | `j2-isotropic` or `j2-kinematic` | Each case runs FEM and DEM and writes `Example2_FEM_Check/fem_dem_comparison.csv` under its hardening-law directory. Use `python run.py j2-kinematic --help` to see the loading and solver options. |

## Citation

```bibtex
@misc{rabczuk2026beyondresiduals,
  title         = {Beyond Residuals: Energy based solutions of partial differential equations using scientific machine learning},
  author        = {Rabczuk, Timon and Wang, Yizheng},
  year          = {2026},
  eprint        = {2609.08239},
  archivePrefix = {arXiv},
  primaryClass  = {physics.comp-ph},
  doi           = {10.48550/arXiv.2609.08239},
  url           = {https://arxiv.org/abs/2609.08239}
}
```
