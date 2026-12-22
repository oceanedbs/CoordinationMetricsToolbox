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

A complete example on simulated data is given in [test_coord_metrics.py](test_coord_metrics.py).
Simulated datasets can be generated (and customized) with
[tests/generate_testing_dataset.py](tests/generate_testing_dataset.py).

## Input data format

One CSV file per trial, comma-separated, with a header row:

| time | joint_i | joint_j | joint_k | *ee_x* | *ee_y* | *ee_z* |
|------|---------|---------|---------|--------|--------|--------|
| ...  | ...     | ...     | ...     | ...    | ...    | ...    |

- The first column is time (in seconds); the following columns are joint angles.
- The last three columns (in italics) are the end-effector position. They are optional: pass
  `end_effector=True` when they are present. Some metrics need them.
- Use `deg=False` if the angles are given in degrees and must be converted to radians.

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
