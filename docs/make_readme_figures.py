"""
Generate the figures shown in the README from the example datasets.

Run from the root of the repository:
    python docs/make_readme_figures.py
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)  # use the toolbox of this repository
import coordination_metrics_toolbox as cm  # noqa: E402

OUT = os.path.join(ROOT, "docs", "images")
os.makedirs(OUT, exist_ok=True)
plt.show = lambda *args, **kwargs: None  # keep figures open so they can be saved


def run(name, fn, *args, **kwargs):
    """Call a plotting method of the toolbox and save its first figure as docs/images/<name>.png."""
    plt.close("all")
    fn(*args, **kwargs)
    plt.figure(plt.get_fignums()[0]).savefig(os.path.join(OUT, name + ".png"), dpi=110, bbox_inches="tight")
    plt.close("all")
    print("saved", name + ".png")


def dataset(folder, name):
    files = sorted(glob.glob(os.path.join(ROOT, "tests", folder, "*.csv")))
    return cm.CoordinationMetrics(files, name=name, end_effector=True, deg=False)


if __name__ == "__main__":
    m1 = dataset("test_dataset1", "Dataset 1")
    m2 = dataset("test_dataset2", "Dataset 2")
    run("joint_angles", m1.plot_joints_angles, None)
    run("crp", m1.compute_continuous_relative_phase, trial=None, plot=True)
    run("angle_angle", m1.compute_angle_angle_plot, trial=None)
    run("jcvpca", m1.compute_jcvpca, m2, plot=True, n_pca=2)
    run("jsvcrp", m1.compute_jsvcrp, m2, plot=True)
