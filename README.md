# Incremental Deep Energy Method

[arXiv:2609.08239](https://arxiv.org/abs/2609.08239) · [Full paper (PDF)](https://arxiv.org/pdf/2609.08239) · [Key results](#key-results) · [Run the examples](#run-the-examples) · [Citation](#citation)

The **Incremental Deep Energy Method** solves history-dependent mechanics problems one load step at a time. In this PyTorch implementation, a neural network predicts the displacement field of a plate with a circular hole under cyclic loading. The [J₂ plasticity examples](J2_plasticity/) show how plastic strain accumulates around the hole and persists after unloading.

The code accompanies [*Beyond Residuals: Energy based solutions of partial differential equations using scientific machine learning*](https://arxiv.org/abs/2609.08239) by Timon Rabczuk and Yizheng Wang (2026). Section 6.1 covers incremental plasticity. Sections 5.1–5.3 provide complementary benchmarks for the Deep Energy Method (DEM).

<details>
<summary>中文简介与主要结果</summary>

**增量深度能量法（Incremental Deep Energy Method）** 将加载过程分成多个增量步。每一步中，神经网络在满足位移边界条件的前提下最小化增量势。求解完成后，程序将塑性应变、等效塑性应变等内部变量传入下一步，从而保留材料的加载历史。

本仓库以带孔板循环加载为主要算例，对比 J₂ 塑性中的各向同性硬化与随动硬化。论文表 3 报告的第 10、20、30 步中，两种模型相对有限元解的 von Mises 应力误差均低于 0.44%，等效塑性应变误差均低于 0.69%。第 40 步，规定位移回到零，孔边仍有残余塑性应变。

仓库还提供 Poisson 方程、线弹性带孔板和超弹性悬臂梁算例，用于比较强形式、弱形式和能量形式，以及不同数值积分方法的影响。

</details>

## How the incremental method works

At step $n+1$, the network represents a displacement field $\mathbf{u}_\theta$ that satisfies the prescribed boundary displacements. The solver holds the previous material state $\mathbf{z}_n$ fixed while it minimizes the incremental potential.

$$
\theta_{n+1} \in \underset{\theta}{\operatorname{argmin}}\;
\Pi_{n+1}\!\left(\mathbf{u}_\theta \,;\, \mathbf{z}_n\right).
$$

1. **Apply the next displacement.** The network takes nodal coordinates as input. The [displacement construction](J2_plasticity/isotropic/DEM_Lib.py#L437-L447) enforces the boundary conditions.
2. **Evaluate the incremental potential.** For each trial displacement, a [radial return algorithm](J2_plasticity/isotropic/DEM_Lib.py#L143-L191) computes stress and plastic strain at the integration points. L-BFGS adjusts the network parameters to minimize the integrated potential.
3. **Save the material state.** At the end of the step, the solver [stores the updated state](J2_plasticity/isotropic/DEM_Lib.py#L366-L378) for the next increment. This includes plastic strain, equivalent plastic strain and, for kinematic hardening, back stress.

## Key results

### Cyclic loading of a plate with a hole

The prescribed displacement follows the cycle **0 → 1 → −1 → 1 → 0** over 40 steps. The paper compares incremental DEM with the finite element method (FEM). Each entry below is the **largest relative error** for that field across steps 10, 20 and 30, computed from [Table 3](https://arxiv.org/pdf/2609.08239#page=59).

| Hardening law | Horizontal displacement | Vertical displacement | von Mises stress | Equivalent plastic strain |
| --- | ---: | ---: | ---: | ---: |
| Isotropic | 0.1849% | 0.0839% | 0.4382% | 0.6886% |
| Kinematic | 0.0754% | 0.0343% | 0.4160% | 0.6878% |

Across both hardening laws, the relative errors stayed below **0.44% for von Mises stress** and **0.69% for equivalent plastic strain** at the three reported steps. Incremental DEM took longer overall than FEM. At step 40, the prescribed displacement returns to zero, but plastic strain remains concentrated around the hole.

![FEM and DEM displacement, von Mises stress and equivalent plastic strain at four stages of cyclic loading](docs/figures/j2-isotropic.png)

*Figure 8. Isotropic hardening at steps 10, 20, 30 and 40. Each panel shows FEM above DEM. [Figure 9](https://arxiv.org/pdf/2609.08239#page=61) shows the corresponding kinematic hardening results, including back stress.*

## Additional benchmarks

### Poisson equation and elastic plate

In the [Poisson example](Poisson/), a physics-informed neural network (PINN) minimizes the equation residual at individual points. A variational PINN (VPINN) tests the residual against a set of functions. DEM minimizes the energy of a trial solution that satisfies the boundary conditions. On the unit square, the [energy solver](Poisson/Poisson_energy.py) evaluates this functional using only first spatial derivatives.

$$
\Pi(u_\theta) = \int_{[0,1]^2} \left(\tfrac{1}{2}\lVert\nabla u_\theta\rVert^2 - f u_\theta\right)\,\mathrm{d}x\,\mathrm{d}y.
$$

Here $f$ is the source term. The trial solution $u_\theta(x,y) = x(1-x)y(1-y)N_\theta(x,y)$ vanishes on all four edges for any network output $N_\theta$.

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

## Run the examples

### J₂ plasticity

Run the [isotropic hardening example](J2_plasticity/isotropic/) to solve the 40-step cycle with FEM and incremental DEM, then plot the fields at selected steps.

```bash
git clone https://github.com/yizheng-wang/Incre_DEM_code.git
cd Incre_DEM_code
python -m pip install torch numpy scipy matplotlib pyvista meshio
python run.py j2-isotropic
python run.py j2-isotropic-plot --steps 10 20 30 40
```

For [kinematic hardening](J2_plasticity/kinematic/), use the same four loading segments with ten steps each.

```bash
python run.py j2-kinematic
python run.py j2-kinematic-plot --steps-per-segment 10
```

Each case writes the per-step comparison to `Example2_FEM_Check/fem_dem_comparison.csv` under its own directory. Use `python run.py j2-kinematic --help` to inspect the loading and solver options.

### Other examples

Run `python run.py --list` to see all cases. The Poisson problem has an analytic solution, so you can check the predictions without external reference data. It requires only PyTorch, NumPy and Matplotlib.

```bash
python run.py poisson-energy
python run.py poisson-strong
python run.py poisson-weak
python run.py poisson-compare
```

The Poisson solvers use CUDA when available and otherwise run on the CPU. They save models, error histories and plots in `Poisson/results/`.

For the plate and beam examples, add `python -m pip install pyevtk openpyxl` to the J₂ setup above. Run each case from the repository root with `python run.py <case>`.

| Paper section | Cases | Reference data and outputs |
| --- | --- | --- |
| [§5.2 · Elastic plate](elasticity_plate/) | `plate-pinn`, `plate-dem`, then `plate-errors` | Training works without Abaqus data. For error plots, set `INCRE_DEM_ABAQUS` to a directory containing `U_mag.npy` and `MISES.npy` in training-point order before running the solvers. |
| [§5.3 · Hyperelastic beam](dem_hyperelasticity/Beam2D/) | `beam-fem`, `beam-all-rules`, then `beam-errors` | Generate the reference with legacy FEniCS (`dolfin`) or set `INCRE_DEM_BEAM_FEM` to an existing `E=1000` reference directory. |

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
