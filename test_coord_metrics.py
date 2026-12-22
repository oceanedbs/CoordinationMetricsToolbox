"""
Tutorial: inter-joint coordination metrics on simulated data.

Run from anywhere with:
    python test_coord_metrics.py

The two simulated datasets (5 trials each) are read from tests/test_dataset1 and
tests/test_dataset2. If a folder is missing or empty, it is generated with
tests/generate_testing_dataset.py.
"""
import glob
import os
import sys

import coordination_metrics_toolbox as cm

ROOT = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.join(ROOT, "tests")
sys.path.insert(0, TESTS_DIR)
from generate_testing_dataset import generate_test_data  # noqa: E402


def load_dataset(folder_name, name, seed):
    """Return a CoordinationMetrics object for tests/<folder_name>, generating the data if needed."""
    folder = os.path.join(TESTS_DIR, folder_name)
    files = sorted(glob.glob(os.path.join(folder, "*.csv")))  # sorted: trial order must not depend on the OS
    if not files:
        print(f"No CSV file in {folder}: generating a simulated dataset.")
        files = sorted(generate_test_data(n=5, folder_name=folder_name, root=TESTS_DIR, seed=seed))
    return cm.CoordinationMetrics(files, name=name, end_effector=True, deg=False)


if __name__ == "__main__":
    m1 = load_dataset("test_dataset1", name="Dataset 1", seed=1)
    m2 = load_dataset("test_dataset2", name="Dataset 2", seed=2)

    # Plot the data (trial=-1: mean of all trials, trial=k: k-th trial)
    m1.plot_joints_angles(-1)
    m1.plot_joints_angular_velocity(4)

    # Inter-joint coordination metrics on one dataset (Dubois et al., 2023)
    res_crp = m1.compute_continuous_relative_phase(trial=4, plot=True)
    res_angle_angle = m1.compute_angle_angle_plot(trial=None)
    res_pca = m1.compute_principal_component_analysis(trial=-1, plot=True, n_components=1)
    res_crosscorr = m1.compute_cross_correlation(trial=-1, plot=True, normalize=True)
    res_ici = m1.compute_interjoint_coupling_interval(trial=-1, plot=True)
    res_correlation = m1.compute_correlation(trial=2, plot=True, type='pearson')
    res_angles_ratio = m1.compute_angle_ratio(trial=None, plot=True)
    res_temporal_coord = m1.compute_temporal_coordination_index(trial=None, plot=True)
    res_zero_crossing = m1.compute_zero_crossing(trial=None, plot=True)
    res_dtw = m1.compute_dynamic_time_warping(trial=None, plot=True)

    # Comparison of two datasets, m1 being the reference (Dubois et al., 2025)
    dist_pca = m1.compute_distance_between_PCs(m2, plot=True)
    res_jcvpca = m1.compute_jcvpca(m2, plot=True, n_pca=2)
    res_jsvcrp = m1.compute_jsvcrp(m2, plot=True)
    print("JsvCRP (rad):\n", res_jsvcrp)
