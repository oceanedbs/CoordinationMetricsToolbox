# Coordination Metrics Toolbox

A Python toolbox to compute and compare **inter-joint coordination metrics** from joint-angle
trajectories of discrete movements (e.g. reaching).

Full API documentation: <https://oceanedbs.github.io/CoordinationMetricsToolbox/index.html>

## Installation

```bash
pip install CoordinationMetricsToolbox
```

or, from a clone of this repository:

```bash
pip install .
```

## Quick start

```python
import glob
import coordination_metrics_toolbox as cm

# One CSV file per trial (repetition of the movement)
ref = cm.CoordinationMetrics(sorted(glob.glob("data/condition_A/*.csv")), name="A", end_effector=True)
new = cm.CoordinationMetrics(sorted(glob.glob("data/condition_B/*.csv")), name="B", end_effector=True)

# Metrics on a single dataset (trial=None: all trials, trial=k: k-th trial, trial=-1: mean trial)
crp = ref.compute_continuous_relative_phase(trial=0, plot=True)
pca = ref.compute_principal_component_analysis(trial=-1, plot=True, n_components=1)

# Comparison of two datasets (ref is the reference)
jcvpca = ref.compute_jcvpca(new, plot=True, n_pca=2)
jsvcrp = ref.compute_jsvcrp(new, plot=True)
```

A complete example on simulated data is given in the notebook [test_coord_metrics.ipynb](test_coord_metrics.ipynb)
(with all results and figures, viewable directly on GitHub) and in the script [test_coord_metrics.py](test_coord_metrics.py).
Simulated datasets can be generated (and customized) with
[tests/generate_testing_dataset.py](tests/generate_testing_dataset.py).

## Example results

The figures below are produced by the toolbox on the simulated datasets of `tests/`
(3 joints, 5 trials per dataset). They can be regenerated with
`python docs/make_readme_figures.py`.

**Input data:** joint angles of all trials of a dataset (`plot_joints_angles`).

<p align="center"><img src="docs/images/joint_angles.png" width="55%" alt="Joint angles of the 5 trials of dataset 1"></p>

**Single-dataset metrics:** Continuous Relative Phase of each pair of joints, one line per trial
(`compute_continuous_relative_phase`, y axis in multiples of π), and angle-angle plots of every pair of joints
(`compute_angle_angle_plot`).

<p align="center"><img src="docs/images/crp.png" width="90%" alt="Continuous Relative Phase of each pair of joints"></p>
<p align="center"><img src="docs/images/angle_angle.png" width="50%" alt="Angle-angle plots of each pair of joints"></p>

**Comparing two datasets:** JcvPCA shows how much each joint contributes to each principal
component in the second dataset compared with the reference (positive: the joint is used more).
JsvCRP measures, for each pair of joints, how much their synchronization changes (area between
the mean CRP curves of the two datasets).

<p align="center">
  <img src="docs/images/jcvpca.png" width="58%" alt="JcvPCA: change of joint contribution to PC1 and PC2">
  <img src="docs/images/jsvcrp.png" width="38%" alt="JsvCRP heatmap for each pair of joints">
</p>

## Input data format

One CSV file per trial, comma-separated, with a header row:

| time | joint_i | joint_j | joint_k | *ee_x* | *ee_y* | *ee_z* |
|------|---------|---------|---------|--------|--------|--------|
| ...  | ...     | ...     | ...     | ...    | ...    | ...    |

- The first column is time (in seconds); the following columns are joint angles.
- The last three columns (in italics) are the end-effector position. They are optional: pass
  `end_effector=True` when they are present. Some metrics need them.
- Joint angles are expected in degrees by default (`deg=True`) and are converted to radians;
  use `deg=False` if they are already in radians. All results are in radians (rad/s for velocities).

## Available metrics

Metrics reviewed in Dubois et al. (2023) [1]:

| Method | Metric |
|---|---|
| `compute_continuous_relative_phase` | Continuous Relative Phase (CRP) |
| `compute_angle_angle_plot` | Angle-angle plots |
| `compute_principal_component_analysis` | Principal Component Analysis (PCA) |
| `compute_distance_between_PCs` | Distance between PCA subspaces of two datasets |
| `compute_cross_correlation` | Cross-correlation |
| `compute_correlation` | Correlation (Pearson / Spearman) |
| `compute_interjoint_coupling_interval` | Inter-joint Coupling Interval (ICI) |
| `compute_angle_ratio` | Angle ratio |
| `compute_temporal_coordination_index` | Temporal Coordination Index (TCI) |
| `compute_zero_crossing` | Zero-crossing |
| `compute_dynamic_time_warping` | Dynamic Time Warping (DTW) |

Not all metrics of [1] are implemented, since some need additional information (e.g. joint positions over time).

Metrics introduced in Dubois et al. (2025) [2] to compare the coordination of two datasets:

| Method | Metric |
|---|---|
| `compute_jcvpca` | Joint Contribution Variation based on PCA (JcvPCA) |
| `compute_jsvcrp` | Joint Synchronization Variation based on CRP (JsvCRP) |

## References

If you use this toolbox, please cite:

1. Dubois O, Roby-Brami A, Parry R, Jarrassé N. A guide to inter-joint coordination
   characterization for discrete movements: a comparative study. *J NeuroEngineering Rehabil.*
   2023;20:132. <https://doi.org/10.1186/s12984-023-01252-2>
   ([PMC10543874](https://pmc.ncbi.nlm.nih.gov/articles/PMC10543874/))
2. Dubois O, Roby-Brami A, Parry R, Jarrassé N. JcvPCA and JsvCRP: A set of metrics to evaluate
   changes in joint coordination strategies. *PLOS ONE.* 2025;20(8):e0325792.
   <https://doi.org/10.1371/journal.pone.0325792>

## Building the documentation locally

```bash
pip install sphinx sphinx_rtd_theme myst_parser
cd docs && make html
```
