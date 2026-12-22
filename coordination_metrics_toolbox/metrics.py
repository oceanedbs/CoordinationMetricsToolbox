import os
import pandas as pd
import matplotlib.pyplot as plt
import itertools
import numpy as np
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import math
import functools
from matplotlib.ticker import MultipleLocator, FuncFormatter
from fastdtw import fastdtw

def _range_normalize(x):
    """Linearly rescale a signal to [-1, 1] (centered on zero). NaNs are ignored."""
    x_min, x_max = np.nanmin(x), np.nanmax(x)
    if x_max == x_min:
        return x * 0.0
    return 2 * (x - x_min) / (x_max - x_min) - 1


def _trapezoid(y, x):
    """Trapezoidal integration compatible with NumPy 1.x and 2.x."""
    if hasattr(np, "trapezoid"):
        return np.trapezoid(y, x)
    return np.trapz(y, x)


#%% Plot style

# Style applied to the figures of the toolbox only (the global matplotlib style is not modified)
_PLOT_RC = {
    "figure.dpi": 100,
    "savefig.dpi": 150,
    "figure.facecolor": "white",
    "figure.constrained_layout.use": True,
    "font.size": 10,
    "axes.titlesize": 10.5,
    "axes.labelsize": 10,
    "axes.edgecolor": "#5A5A5A",
    "axes.labelcolor": "#262626",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#E8E8E8",
    "grid.linewidth": 0.8,
    "xtick.color": "#5A5A5A",
    "ytick.color": "#5A5A5A",
    "legend.frameon": False,
    "lines.linewidth": 1.6,
    "lines.solid_capstyle": "round",
}
_PAIR_PALETTE = "Set2"
_TEXT_COLOR = "#262626"
_POS_COLOR, _NEG_COLOR = "#C44E52", "#4C72B0"


def _styled(method):
    """Decorator: run a plotting method with the style of the toolbox."""
    @functools.wraps(method)
    def wrapper(*args, **kwargs):
        with plt.rc_context(_PLOT_RC):
            return method(*args, **kwargs)
    return wrapper


def _suptitle(fig, title, subtitle=None):
    """Bold figure title, with an optional second line in regular weight."""
    # mathtext renders "-" as a spaced minus sign: use a typographic hyphen instead
    bold = r"$\bf{" + title.replace(" ", r"\ ").replace("_", r"\_").replace("-", "\u2010") + "}$"
    fig.suptitle(bold + ("\n" + subtitle if subtitle else ""), fontsize=11.5, color=_TEXT_COLOR)


def _pi_label(value, _pos=None):
    """Format a value in radians as a multiple of pi/2."""
    k = int(round(value / (np.pi / 2)))
    if k == 0:
        return "0"
    num, den = (k, 2) if k % 2 else (k // 2, 1)
    sign = "-" if num < 0 else ""
    num = abs(num)
    top = "π" if num == 1 else f"{num}π"
    return sign + (top if den == 1 else f"{top}/2")


def _pi_axis(ax):
    """Put y ticks at multiples of pi/2 (or pi when the range is large)."""
    low, high = ax.get_ylim()
    span = high - low
    if span <= 3 * np.pi:
        base = np.pi / 2
    elif span <= 8 * np.pi:
        base = np.pi
    else:
        return
    ax.yaxis.set_major_locator(MultipleLocator(base))
    ax.yaxis.set_major_formatter(FuncFormatter(_pi_label))


def _rotate_if_long(ax, max_chars=40):
    """Rotate the x tick labels when they would overlap."""
    labels = [t.get_text() for t in ax.get_xticklabels()]
    if sum(len(t) for t in labels) > max_chars:
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")


def _first_row_of_last_block(df):
    """First row of the last block of consecutive index values of a DataFrame."""
    breaks = np.where(np.diff(df.index) != 1)[0] + 1
    start = breaks[-1] if len(breaks) else 0
    return df.iloc[start:start + 1]


def generate_palette(n):
    """
    Generate a color palette with `n` colors using the 'viridis' colormap.

    Parameters
        n : int
            The number of colors to generate.

    Returns
        colors : list
            A list of RGBA color tuples.
    """
    
    cmap = plt.get_cmap('viridis')
    colors = [cmap(i / n) for i in range(n)]
    return colors

def get_pca_frame(data, n_components=2):
    """
    Perform Principal Component Analysis (PCA) on the given data and return the PCA frame.

    Parameters
        data : array-like, shape (n_samples, n_features)
            The input data to perform PCA on.
        n_components : int, optional, default=2
            The number of principal components to compute.

    Returns
        components : array, shape (n_components, n_features)
            The principal components of the data.
        explained_variance_ratio : array, shape (n_components,)
            The amount of variance explained by each of the selected components.

    Notes
        The data is centered (mean subtracted) by the PCA, but not scaled.
    """

    pca = PCA(n_components=n_components)  # PCA centers the data (no scaling)
    pca.fit(data)

    # pca.components_[0,:] contains the first vector of the PCA frame
    # pca.components_[1,:] contains the second vector of the PCA frame

    components = pca.components_
    explained_variance_ratio = pca.explained_variance_ratio_
    return components, explained_variance_ratio




class CoordinationMetrics():
    """
    This class provides a toolbox for computing various coordination metrics from joint angle data. 

    It includes methods for loading data, setting angle names, computing velocities, and various 
    coordination metrics such as continuous relative phase, principal component analysis, 
    cross-correlation, and more.

    Attributes
    ----------
    list_files_angles : list
        List of file paths to the CSV files containing joint angle data.
    list_name_angles : list 
        List of names corresponding to the angles.
    name : str  
        Name of the dataset instance.
    end_effector : bool
        Flag indicating if the data contains end-effector data.
    deg : bool
        Flag indicating if the angles in the input files are in degrees. If True, they are
        converted to radians when loaded. Internally, angles are always in radians.
    freq : float
        Frequency of the data.
    data_joints_angles : list
        List of pandas DataFrames containing joint angle data.
    list_name_velocities : list
        List of names of the velocities of the angles.
    angles_combinations : list
        List of all possible combinations of angles.
    n_dof : int
        Number of degrees of freedom.
        
    Methods
    -------
    load_csv_files()
        Loads joint angle data from a list of CSV files.
    set_angle_names()
        Sets the names of the angles based on the data provided.
    set_velocities_names()
        Sets the names of the velocities of the angles.
    set_angles_combinations()
        Sets the combinations of angles for computing inter-joint coordination metrics.
    rename_time_column()
        Renames the first column of each DataFrame in the `data_joints_angles` attribute to "time".
    rename_end_effector_columns()
        Renames the columns of the end-effector data.
    compute_end_effector_velocity()
        Computes the velocity of the end-effector data.
    set_n_dof()
        Sets the number of degrees of freedom (n_dof) for the object.
    convert_angles_to_radians()
        Converts the joint angles from degrees to radians.
    compute_joints_angular_velocity()
        Computes the angular velocity for each joint angle in the dataset.
    plot_joints_angles(trial=None)
        Plots the joint angles for the specified trial, all trials, or mean trial.
    plot_joints_angular_velocity(trial=None)
        Plots the joint angular velocities for the specified trial.
    compute_continuous_relative_phase(trial=None, plot=False)   
        Compute the Continuous Relative Phase (CRP) for joint angles.
    compute_angle_angle_plot(trial=None)
        Generates an angle-angle plot for joint angles data.
    compute_principal_component_analysis(trial=None, plot=False, n_components=2)
        Compute Principal Component Analysis (PCA) on joint angle data.
    compute_cross_correlation(trial=None, plot=False, normalize=False)
        Compute the cross-correlation between joint angles for a given trial or all trials.
    compute_interjoint_coupling_interval(trial=None, plot=False)
        Computes the Interjoint Coupling Interval (ICI) for the given trial or all trials.
    get_pca_subspace(n_components=None)
        Computes the PCA (Principal Component Analysis) subspace for the given data.
    

    Examples
    --------
    >>> list_files_angles = ["data/angles1.csv", "data/angles2.csv"]
    >>> list_name_angles = ["angle1", "angle2", "angle3"]
    >>> m = CoordinationMetrics(list_files_angles, list_name_angles, "Test Data", end_effector = False, deg=False)
    >>> m.compute_continuous_relative_phase(trial=4, plot=True)  
    """
    

    def __init__(self, list_files_angles, list_name_angles=None, name=None, end_effector=False,  deg=True, freq=None):
        """Initialize the CoordinationMetrics object.

        Parameters
        list_files_angles : list
            List of file paths to the CSV files containing joint angle data.
        list_name_angles : list, optional
            List of names corresponding to the angles. Defaults to None.
        name : str, optional
            Name of the dataset instance. Defaults to None.
        end_effector : bool, optional
            Flag indicating if the data contains end-effector data. Defaults to False.
        deg : bool, optional
            True (default) if the angles in the input files are in degrees: they are converted
            to radians when loaded. False if they are already in radians. Internally, angles
            are always in radians (and angular velocities in rad/s).
        freq : float, optional
            Frequency of the data. Defaults to None.

        Returns
        None
        """


        self.list_files_angles = list_files_angles
        self.list_name_angles = list_name_angles
        if name is not None:
            self.name = name
        else:
            # Default name
            self.name = "Dataset"
        self.end_effector = end_effector
        self.deg = deg
        self.freq = freq

        # Load data and initialize fields correctly
        self.load_csv_files()
        self.set_angle_names()
        self.set_velocities_names() 
        self.set_angles_combinations()
        self.rename_time_column()
        self.set_n_dof()

        # Angles are stored in radians: convert them if the input is in degrees
        if deg:
            self.convert_angles_to_radians()

        # If end effector is provided, rename columns and compute velocity
        if self.end_effector:
            self.rename_end_effector_columns()  
            self.compute_end_effector_velocity()

        # Compute angular velocity of the joints
        self.compute_joints_angular_velocity()  

        return None


    #%% Plotting helpers

    def _joint_colors(self):
        """Color of each joint, identical in all the figures of the toolbox."""
        names = list(self.list_name_angles)
        return dict(zip(names, sns.color_palette("deep", len(names))))

    def _pair_colors(self):
        """Color of each pair of joints, identical in all the figures of the toolbox."""
        keys = [f"{a1}_{a2}" for a1, a2 in self.angles_combinations]
        return dict(zip(keys, sns.color_palette(_PAIR_PALETTE, len(keys))))

    def _subtitle(self, title, n_trials=None):
        """Second line of the figure titles: dataset name and trials used."""
        if n_trials is not None and n_trials > 1:
            title = f"{title} (n = {n_trials})"
        return f"{self.name}  ·  {title}"

    def _plot_time_series(self, data, columns, ylabel, name, title):
        """Plot one signal per joint over time, for one or several trials."""
        colors = self._joint_colors()
        single = len(data) == 1
        fig, ax = plt.subplots(figsize=(7.5, 4))
        for k, df in enumerate(data):
            for angle, col in zip(self.list_name_angles, columns):
                ax.plot(df["time"], df[col], color=colors[angle],
                        lw=1.9 if single else 1.2, alpha=0.95 if single else 0.6,
                        label=angle if k == 0 else None)
        ax.axhline(0, color="#5A5A5A", lw=0.6, zorder=0)
        ax.margins(x=0)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(ylabel)
        leg = ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), handlelength=1.5)
        for line in leg.get_lines():
            line.set_alpha(1)
            line.set_linewidth(2.5)
        _suptitle(fig, name, self._subtitle(title, len(data)))
        return fig

    def _plot_pairs(self, data, x_col, prefix, xlabel, ylabel, name, title, pi_axis=False):
        """One panel per pair of joints, with one line per trial."""
        pairs = self.angles_combinations
        n = len(pairs)
        if n == 0:
            return None
        ncols = min(n, 3)
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.1 * ncols, 3.2 * nrows),
                                 sharex=True, sharey=True, squeeze=False)
        colors = self._pair_colors()
        single = len(data) == 1
        for ax, (a1, a2) in zip(axes.flat, pairs):
            for d in data:
                ax.plot(d[x_col], d[prefix + a1 + "_" + a2], color=colors[f"{a1}_{a2}"],
                        lw=1.9 if single else 1.2, alpha=0.95 if single else 0.7)
            ax.set_title(f"{a1} – {a2}")
            ax.margins(x=0)
        for ax in axes.flat[n:]:
            ax.set_visible(False)
        if pi_axis:
            _pi_axis(axes.flat[0])
        fig.supxlabel(xlabel, fontsize=10)
        fig.supylabel(ylabel, fontsize=10)
        _suptitle(fig, name, self._subtitle(title, len(data)))
        return fig

    def _plot_angle_angle(self, trials, title):
        """Angle-angle plots of every pair of joints (lower triangle), one line per trial."""
        names = list(self.list_name_angles)
        m = len(names) - 1
        if m < 1:
            return None
        fig, axes = plt.subplots(m, m, figsize=(2.9 * m + 0.6, 2.9 * m + 0.4), squeeze=False)
        palette = sns.color_palette("crest", len(trials)) if len(trials) > 1 else [sns.color_palette("deep")[0]]
        for i in range(m):
            for j in range(m):
                ax = axes[i, j]
                if j > i:
                    ax.set_visible(False)
                    continue
                jx, jy = names[j], names[i + 1]
                for d, c in zip(trials, palette):
                    ax.plot(d[jx], d[jy], color=c, lw=1.4, alpha=0.85)
                    ax.plot(d[jx].iloc[0], d[jy].iloc[0], "o", color=c, ms=4,
                            markeredgecolor="white", markeredgewidth=0.6)
                if i == m - 1:
                    ax.set_xlabel(f"{jx} (rad)")
                if j == 0:
                    ax.set_ylabel(f"{jy} (rad)")
        _suptitle(fig, "Angle-angle plots", self._subtitle(title, len(trials)) + "  ·  ● start")
        return fig

    def _plot_metric(self, df, x, y, ylabel, name, title, per="pair"):
        """Bar plot of a scalar metric per joint or pair of joints: mean ± SD over trials, and one dot per trial."""
        df = df.copy()
        df[y] = pd.to_numeric(df[y], errors="coerce")
        if per == "pair":
            keys = [f"{a1}_{a2}" for a1, a2 in self.angles_combinations]
            labels = {f"{a1}_{a2}": f"{a1} – {a2}" for a1, a2 in self.angles_combinations}
            colors = self._pair_colors()
        else:
            keys = list(self.list_name_angles)
            labels = {k: k for k in keys}
            colors = self._joint_colors()
        keys = [k for k in keys if k in set(df[x])]
        n_trials = df["trial"].nunique() if "trial" in df else 1
        fig, ax = plt.subplots(figsize=(max(3.8, 1.15 * len(keys) + 1.8), 3.9))
        sns.barplot(data=df, x=x, y=y, order=keys, hue=x, hue_order=keys,
                    palette=[colors[k] for k in keys], legend=False, width=0.62, saturation=1,
                    errorbar="sd" if n_trials > 1 else None, capsize=0.18,
                    err_kws={"linewidth": 1.2, "color": "#3A3A3A"}, ax=ax)
        if n_trials > 1:
            sns.stripplot(data=df, x=x, y=y, order=keys, color="#2B2B2B", size=3.8,
                          jitter=0.12, alpha=0.75, ax=ax)
        ax.axhline(0, color="#5A5A5A", lw=0.8)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels([labels[k] for k in keys])
        _rotate_if_long(ax)
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("")
        ax.set_ylabel(ylabel)
        subtitle = self._subtitle(title, n_trials)
        if n_trials > 1:
            subtitle += "  ·  mean ± SD, dots: trials"
        _suptitle(fig, name, subtitle)
        return fig

    def load_csv_files(self):
        """Loads joint angle data from a list of CSV files.

        This method reads CSV files specified in `self.list_files_angles` and 
        stores the data in `self.data_joints_angles`. Each file is expected to 
        have a header row.

        Raises:
            FileNotFoundError: If any file in `self.list_files_angles` does not exist.
            ValueError: If any file in `self.list_files_angles` is not a CSV file.
        """
        # Create an empty list to store the data
        self.data_joints_angles = []

        # Load the data from each file
        for f in self.list_files_angles:
            if not os.path.exists(f):
                raise FileNotFoundError(f"File {f} not found.")
            if not f.endswith(".csv"):
                raise ValueError(f"File {f} is not a CSV file.")
            self.data_joints_angles.append(pd.read_csv(f, sep=",", header=[0]))



    def set_angle_names(self):
        """Sets the names of the angles based on the data provided.

        This method assigns the list of angle names to the `list_name_angles` attribute.
        If `list_name_angles` is None and `end_effector` is False, it sets `list_name_angles`
        to all columns of `data_joints_angles[0]` except the first one.
        If `list_name_angles` is None and `end_effector` is True, it sets `list_name_angles`
        to all columns of `data_joints_angles[0]` except the first one and the last three.

        Parameters
        ----------
            list_name_angles : list 
                The list of angle names.
            data_joints_angles : list
                A list containing data frames with joint angles.
            end_effector : bool
                A flag indicating whether the end effector is considered.
        """
        

        if self.list_name_angles is None and not self.end_effector:
            self.list_name_angles = self.data_joints_angles[0].columns[1:]
        elif self.list_name_angles is None and self.end_effector: 
            self.list_name_angles= self.data_joints_angles[0].columns[1: -3]

    def set_velocities_names(self):
        """
        Sets the names of the velocities of the angles.
        This method sets the names of the velocities of the angles by appending "_velocity"
        to the names of the angles.

        Parameters:
            list_name_angles (list): A list containing the names of the angles.
            list_name_velocities (list): A list containing the names of the velocities of the angles.
        """

        self.list_name_velocities = [f"{angle}_velocity" for angle in self.list_name_angles]

    def set_angles_combinations(self):
        """
        Sets the combinations of angles for computing inter-joint coordination metrics.
        This method generates all possible combinations of angles from the list of angle names
        and stores them in the `angles_combinations` attribute.

        Parameters:
            list_name_angles (list): A list containing the names of the angles.
            angles_combinations (list): A list containing all possible combinations of angles.
        """

        self.angles_combinations = list(itertools.combinations(self.list_name_angles, 2))

    def rename_time_column(self):
        """
        Renames the first column of each DataFrame in the `data_joints_angles` attribute to "time".

        This method iterates over the list of DataFrames stored in the `data_joints_angles` attribute
        and renames the first column of each DataFrame to "time".

        Returns:
            None
        """

        for df in self.data_joints_angles:
            df.rename(columns={df.columns[0]: "time"}, inplace=True)

    def rename_end_effector_columns(self):
        """
        Renames the columns of the end-effector data.

        This method renames the columns of the end-effector data to "ee_x", "ee_y", and "ee_z".
        The function iterates over all dataframes containing joints angles.

        Returns:
            None
        """

        for df in self.data_joints_angles:
            df.rename(columns={df.columns[-3]: "ee_x", df.columns[-2]: "ee_y", df.columns[-1]: "ee_z"}, inplace=True)

    def compute_end_effector_velocity(self):
        """
        Computes the velocity of the end-effector data.

        This method computes the velocity of the end-effector data by taking the derivative of the
        "ee_x", "ee_y", and "ee_z" columns. The velocity is stored in the "ee_x_velocity",
        "ee_y_velocity", and "ee_z_velocity" columns. The global end-effector velocity is also computed
        and stored in the "ee_velocity" column. 

        Returns:
            None
        """

        for df in self.data_joints_angles:
            for col, vel_col in zip(["ee_x", "ee_y", "ee_z"], ["ee_x_velocity", "ee_y_velocity", "ee_z_velocity"]):
                df[vel_col] = df[col].diff()/df["time"].diff()
            df["ee_velocity"] = np.sqrt(df["ee_x_velocity"]**2 + df["ee_y_velocity"]**2 + df["ee_z_velocity"]**2)

    def set_n_dof(self):
        """
        Sets the number of degrees of freedom (n_dof) for the object.
        This method calculates the number of degrees of freedom by determining the length of the 
        list_name_angles attribute and assigns this value to the n_dof attribute.

        Parameters:
            n_dof (int): The number of degrees of freedom.
            list_name_angles (list): A list containing the names of the angles.

        Returns:
            None
        """

        self.n_dof = len(self.list_name_angles)

    def convert_angles_to_radians(self):
        """
        Converts the joint angles from degrees to radians.

        This method converts the joint angles from degrees to radians by multiplying the values
        in the `data_joints_angles` attribute by the conversion factor pi/180.

        Parameters:
            data_joints_angles (list of DataFrames): A list containing DataFrames with joint angle data.

        Returns:
            None
        """

        for df in self.data_joints_angles:
            for col in self.list_name_angles:
                df[col] = df[col] * (np.pi / 180)


#%% Compute angular velocity of the joints

    def compute_joints_angular_velocity(self):
        """
        Computes the angular velocity for each joint angle in the dataset.

        This method calculates the angular velocity for each joint angle by taking the difference
        between consecutive angle values and dividing by the time difference. The resulting angular
        velocities are stored in new columns with the suffix '_velocity'.

        Parameters:
            None

        Returns:
            None
            """
        

        for df in self.data_joints_angles:
            for col, vel_col in zip(self.list_name_angles, self.list_name_velocities):
                df[vel_col] = df[col].diff()/df["time"].diff()


    #%% Plotting functions

    @_styled
    def plot_joints_angles(self, trial=None):
        """
        Plots the joint angles for the specified trial, all trials, or mean trial.

        Parameters:
            trial (int, optional): The index of the trial to plot. If None, plots all trials. If -1, plots the mean of all trials. Defaults to None.
            
        Raises:
            ValueError: If the trial index is out of range.
            The plot will display the joint angles over time for the specified trial(s).
            The x-axis represents time, and the y-axis represents the joint angles.
            The y-axis is in radians (angles are converted to radians when loaded).
            The plot title will include the name of the trial(s) and, if available, the name of the dataset.
        """
        

        if trial == None:
            data = self.data_joints_angles
            title = "All trials"
        elif trial >= len(self.data_joints_angles) or trial < -1:
            raise ValueError(f"Trial index {trial} out of range. Only {len(self.data_joints_angles)} trials available.")
        elif trial == -1:
            data = [self.get_mean_data()]
            title = "Mean of all trials"
        else : 
            data = [self.data_joints_angles[trial]]
            title = f"Trial {trial}"

        self._plot_time_series(data, list(self.list_name_angles), "Angle (rad)", "Joint angles", title)
        plt.show()
    
    @_styled
    def plot_joints_angular_velocity(self, trial=None):    
        """
        Plots the joint angular velocities for the specified trial.

        Parameters:
            trial (int): The index of the trial to plot. If None, plots all trials. If -1  plots the mean of all trials.

        Raises:
            ValueError: If the trial index is out of range.

        Returns:
            None
        """
        if trial == None:
            data = self.data_joints_angles
            title = "All trials"
        elif trial >= len(self.data_joints_angles) or trial < -1:
            raise ValueError(f"Trial index {trial} out of range. Only {len(self.data_joints_angles)} trials available.")
        elif trial == -1:
            data = [self.get_mean_data()]
            title = "Mean of all trials"
        else:
            data = [self.data_joints_angles[trial]]
            title = f"Trial {trial}"

        self._plot_time_series(data, list(self.list_name_velocities), "Angular velocity (rad/s)",
                               "Joint angular velocities", title)
        plt.show()

#%% Inter-joint coordination metrics

    @_styled
    def compute_continuous_relative_phase(self, trial=None, plot=False, normalize=True):
        """
        Compute the Continuous Relative Phase (CRP) for joint angles.

        Parameters:
            trial : int, optional
                Index of the trial to compute the CRP for. If None, computes CRP for all trials.
                If -1, computes CRP for the mean of all trials. Default is None.
            plot : bool, optional
            If True, plots the CRP for the specified trial(s). Default is False.
            normalize : bool, optional
                If True (default), joint angle and angular velocity are each range-normalized
                to [-1, 1] (centered on zero) within each trial before the phase angle is
                computed, as required for CRP (Dubois et al., 2025). Without normalization
                the phase angle depends on the units and amplitudes of angle and velocity.

        Returns:
            data : list of pandas.DataFrame
                List of DataFrames containing the joint angles and their computed phases, 
                as well as the CRP for the specified trial(s).

        Raises:
            ValueError
                If the specified trial index is out of range.

        Notes:
            The function computes the phase for each joint using the arctangent of the 
            (normalized) joint angle velocity and the (normalized) joint angle. It then computes the CRP between 
            specified pairs of joints (angles_combinations) by unwrapping the difference 
            between their phases. If plotting is enabled, it generates plots of the CRP 
            over time for the specified trial(s).
        """
        

        if trial == None: 
            data = self.data_joints_angles
            title = "All trials"
        elif trial >= len(self.data_joints_angles) or trial < -1:
            raise ValueError(f"Trial index {trial} out of range. Only {len(self.data_joints_angles)} trials available.")
        elif trial == -1:
            data = [self.get_mean_data()]
            title = "Mean of all trials"
        else:
            data = [self.data_joints_angles[trial]]
            title = f"Trial {trial}"    
        #compute the phase for each joint
        for d in data:
            for angle, angle_vel in zip(self.list_name_angles, self.list_name_velocities):
                pos, vel = d[angle], d[angle_vel]
                if normalize:
                    pos, vel = _range_normalize(pos), _range_normalize(vel)
                d[f"{angle}_phase"] = np.arctan2(vel, pos)

            for a1, a2 in self.angles_combinations:
                #create column and fill with NaN
                d['CRP_'+a1+'_'+a2] = np.nan
                #compute relative phase, without considering the first row that is NaN
                d.loc[1:, 'CRP_'+a1+'_'+a2] = np.unwrap(d.loc[1:, a1+'_phase'] - d.loc[1:, a2+'_phase'])

        #plot the CRP
        if plot:
            self._plot_pairs(data, 'time', 'CRP_', 'Time (s)', 'CRP (rad)',
                             'Continuous Relative Phase', title, pi_axis=True)
            plt.show()
        return data


    @_styled
    def compute_angle_angle_plot(self, trial=None):
        """
        Generates an angle-angle plot for joint angles data.

        Parameters:
            trial (int, optional): The index of the trial to plot. If None, all trials are concatenated and plotted.
                        If -1, the mean of all trials is plotted. Defaults to None.

        Returns:
            DataFrame: The data used for plotting.

        Raises:
            ValueError: If the trial index is out of range.
        """
        
        if trial == None:
            data = self.get_concatenate_data()
            title = "All trials"
        elif trial >= len(self.data_joints_angles) or trial < -1:
            raise ValueError(f"Trial index {trial} out of range. Only {len(self.data_joints_angles)} trials available.")
        elif trial==-1:
            data = self.get_mean_data()
            title = "Mean of all trials"
        else:
            data = self.data_joints_angles[trial]
            title = f"Trial {trial}"

        trials = self.data_joints_angles if trial is None else [data]
        self._plot_angle_angle(trials, title)
        plt.show()
    
        return data

    @_styled
    def compute_principal_component_analysis(self, trial=None, plot=False, n_components=2):
        """
        Compute Principal Component Analysis (PCA) on joint angle data.

        Parameters:
            trial : int, optional
                Index of the trial to analyze. If None, all trials are concatenated.
                If -1, the mean of all trials is used. Default is None.
            plot : bool, optional
                If True, plots the PCA components. Default is False.
            n_components : int, optional
                Number of principal components to compute. Default is 2.

        Returns:
            pca : PCA object
                Fitted PCA object containing the principal components.

        Raises:
            ValueError
                If the trial index is out of range.
        """
        
        if trial == None: 
            data = self.get_concatenate_data()
            title = "All trials"
        elif trial >= len(self.data_joints_angles) or trial < -1:
            raise ValueError(f"Trial index {trial} out of range. Only {len(self.data_joints_angles)} trials available.")
        elif trial == -1:
            data = self.get_mean_data()
            title = "Mean of all trials"
        else:
            data = self.data_joints_angles[trial]
            title = f"Trial {trial}"
        
        #standardize the data
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data)

        #compute the PCA for each joint
        pca = PCA(n_components=n_components)
        pca.fit(data[self.list_name_angles])

        #plot the PCA
        if plot:      
            names = list(self.list_name_angles)
            colors = self._joint_colors()
            width = max(3.2, 0.85 * len(names) + 1.2)
            fig, axes = plt.subplots(1, n_components, figsize=(width * n_components, 3.7),
                                     sharey=True, squeeze=False)
            for n, ax in enumerate(axes[0]):
                ax.bar(names, pca.components_[n], color=[colors[a] for a in names], width=0.62)
                ax.axhline(0, color="#5A5A5A", lw=0.8)
                ax.set_title(f"PC{n + 1}  ({pca.explained_variance_ratio_[n]:.0%} of variance)")
                ax.grid(axis="x", visible=False)
                _rotate_if_long(ax)
            axes[0, 0].set_ylim(-1.05, 1.05)
            axes[0, 0].set_ylabel("Joint weight")
            _suptitle(fig, "Principal Component Analysis", self._subtitle(title))
            plt.show()
    
        return pca

    @_styled
    def compute_cross_correlation(self, trial=None, plot=False, normalize=False):
        """
        Compute the cross-correlation between joint angles for a given trial or all trials.

        Parameters:
            trial : int, optional 
                Index of the trial to compute cross-correlation for. If None, computes for all trials. If -1, computes for the mean of all trials.  Defaults to None.
            plot : bool, optional
                If True, plots the cross-correlation results. Defaults to False.
            normalize : bool, optional
                If True, each joint angle is z-scored (zero mean, unit variance) before computing the
                cross-correlation. The stored joint angles are not modified. Defaults to False.

        Returns:
            data : list
                A list of DataFrames containing the cross-correlation results for each trial.

        Raises:
            ValueError: If the trial index is out of range.
        """

        if trial == None: 
            data = self.get_data_joints_angles()
            title = "All trials"
        elif trial >= len(self.data_joints_angles) or trial < -1:
            raise ValueError(f"Trial index {trial} out of range. Only {len(self.data_joints_angles)} trials available.")
        elif trial == -1:
            data = [self.get_mean_data()]
            title = "Mean of all trials"
        else:
            data = [self.data_joints_angles[trial]]
            title = f"Trial {trial}"

        def signal(d, col):
            # Normalize a copy of the signal: the stored joint angles must not be modified
            x = d[col]
            return (x - x.mean()) / x.std() if normalize else x

        for a1, a2 in self.angles_combinations:
            for d in data:
                #compute cross-correlation
                d['CrossCorr_'+a1+'_'+a2] = np.correlate(signal(d, a1), signal(d, a2), mode='same')
                d['CrossCorr_Lag']=np.arange(-len(d)//2,len(d)//2)
                
        if plot:
            self._plot_pairs(data, 'CrossCorr_Lag', 'CrossCorr_', 'Lag (samples)', 'Cross-correlation',
                             'Cross-correlation', title)
            plt.show()

        return data
    
    @_styled
    def compute_interjoint_coupling_interval(self, trial=None, plot=False):
        """
        Computes the Interjoint Coupling Interval (ICI) for the given trial or all trials.

        Parameters:
            trial : int, optional
                The index of the trial to compute the ICI for. If None, computes the ICI for all trials.
                If -1, computes the ICI for the mean of all trials. Default is None.
            plot : bool, optional
                If True, plots the ICI results using a bar plot. Default is False.
        
        Returns:
            pd.DataFrame
                A DataFrame containing the ICI results with columns 'trial', 'joints', and 'ICI'.
        
        Raises:
            ValueError
                If the trial index is out of range.
        
        Notes:
            The ICI is computed as the difference in deactivation times between two joints.
            The deactivation time is defined as the first element of the last block of consecutive indices
            where the joint's velocity is less than 5% of its maximum velocity.
        """
    
        if trial == None: 
            data = self.get_data_joints_angles()
            title = "All trials"
        elif trial >= len(self.data_joints_angles) or trial < -1:
            raise ValueError(f"Trial index {trial} out of range. Only {len(self.data_joints_angles)} trials available.")
        elif trial == -1:
            data = [self.get_mean_data()]
            title = "Mean of all trials"
        else:
            data = [self.data_joints_angles[trial]]
            title = f"Trial {trial}"
        
        # Create an empty confusion matrix with the joint angles as columns and rows
        ici_results = pd.DataFrame(columns=['trial', 'joints', 'ICI'])

        for i,d in enumerate(data) :
            for a1, a2 in self.angles_combinations:
                #compute ICI
                end_of_movement1 = d[(d[a1+'_velocity'] < 0.05 * d[a1+'_velocity'].max())]
                end_of_movement2 = d[(d[a2+'_velocity'] < 0.05 * d[a2+'_velocity'].max())]

                # Find the intervals where the indices are consecutive and selet the last block for the end of the movement
                #Then select the first element of the last block as the deactivation time of the joint
                end_of_movement1 = _first_row_of_last_block(end_of_movement1)
                end_of_movement2 = _first_row_of_last_block(end_of_movement2)

                #Compute the ICI
                ici_results.loc[len(ici_results)] = ({'trial': i, 'joints': f'{a1}_{a2}', 'ICI': end_of_movement2['time'].values[0] - end_of_movement1['time'].values[0]})

        if plot:
            self._plot_metric(ici_results, 'joints', 'ICI', 'ICI (s)', 'Interjoint Coupling Interval', title)
            plt.show()

        return ici_results
    
    def get_pca_subspace(self, n_components=None):
        """
        Computes the PCA (Principal Component Analysis) subspace for the given data.
        
        Parameters:
            n_components (int, optional): Number of principal components to keep. 
                If None, the number of components will be set to the number of degrees of freedom (self.n_dof).
        
        Returns:
            DataFrame: A DataFrame containing the PCA-transformed data with the specified number of components.
        """
        
        
        if n_components is None:
            n_components = self.n_dof
        data = self.get_concatenate_data()
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data[self.list_name_angles])

        return get_pca_frame(data_scaled, n_components)
    
    @_styled
    def compute_distance_between_PCs(self, cm2, n_components = None, plot=False):
        
        """
        Computes the distance between the principal components (PCs) of the joint angles.
        
        From Bockemühl Till, Troje NF, Dürr V. Inter‑joint coupling and joint angle synergies of human catching movements. Hum Mov Sci. 2010;29(1):73–93.
        https:// doi. org/ 10. 1016/j. humov. 2009. 03. 003.
        Distance between PCs is defined as dist(U, V ) = np.sqrt(1 − s^2), with s being the minimum singular value of the matrix W = min(U^T V ).
        
        Parameters:
            cm2 : CoordinationMetrics
                The CoordinationMetrics object to compare the distance between PCs with.
            trial : int
                The index of the trial to compute the distance between PCs for. Default is None and uses all the data. If -1, uses the mean joints data
            plot : bool
                Flag to indicate whether to plot the distance between PCs. Default is False.
        
        Raises:
            ValueError: If the trial index is out of range.
        
        Returns:
            res_dist_pca: A dataframe containing the distance between PCs for each pair of joints, one row per trial.
        """

        #Compute PCA on both datasets that will define U and V
        res_dist_pca = pd.DataFrame(columns=['datasetA', 'datasetB', 'distance', 'angle'])
        subspaceA, _ = self.get_pca_subspace(n_components=n_components) # U
        subspaceB, _ = cm2.get_pca_subspace(n_components=n_components) # V

        U = subspaceA
        V = subspaceB


        # Verify dimension subspaces
        if U.shape[1] > U.shape[0]:
            U = U.T
        if V.shape[1] > V.shape[0]:
            V = V.T

        # Singular value decomposition of the matrix U^T V
        S = np.linalg.svd(np.dot(U.T, V), compute_uv=False)

        # Compute the minimum of SVD
        Smin = np.min(S)

        # Compute the distance
        d = np.real(np.sqrt(1 - Smin * Smin))
        angle = np.arcsin(d) * 180 / np.pi       
        
        res_dist_pca.loc[len(res_dist_pca)] = {'datasetA': self.get_name(), 'datasetB': cm2.get_name(), 'distance': d, 'angle': angle}

        if plot:
            fig, ax = plt.subplots(figsize=(5.5, 1.9))
            ax.barh([0], [d], color=sns.color_palette("deep")[0], height=0.5)
            ax.text(d + 0.02, 0, f"{d:.2f}  ({angle:.1f}°)", va="center", color=_TEXT_COLOR)
            ax.set_xlim(0, 1.15)
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
            ax.grid(axis="y", visible=False)
            ax.set_xlabel("Distance between PC subspaces (0: identical, 1: orthogonal)")
            _suptitle(fig, "Distance between PCs", f"{cm2.get_name()} vs {self.get_name()}")
            plt.show()


        return res_dist_pca

        
    @_styled
    def compute_correlation(self, trial=None, plot=False, type='pearson'):
        """
        Compute the correlation between joint angles for a given trial or all trials.

        Parameters:
            trial : int, optional
                The index of the trial to compute the correlation for. If None, computes the correlation for all trials.
                If -1, computes the correlation for the mean of all trials. Default is None.
            plot : bool, optional
                If True, plots the correlation results. Default is False.
            type : str, optional
                The type of correlation to compute. Options are 'pearson', 'kendall', or 'spearman'. Default is 'pearson'.
        
        Returns:
            pd.DataFrame
                A DataFrame containing the correlation results with columns ['trial', 'joints', 'correlation'].
        
        Raises:
            ValueError
                If the trial index is out of range.
        
        Notes:
            The method computes the correlation between all combinations of joint angles specified in `self.angles_combinations`.
        """
        
        if trial == None:
            data = self.get_data_joints_angles()
            title = "All trials"
        elif trial >= len(self.data_joints_angles) or trial < -1:
            raise ValueError(f"Trial index {trial} out of range. Only {len(self.data_joints_angles)} trials available.")
        elif trial == -1:
            data = [self.get_mean_data()]
            title = "Mean of all trials"
        else:
            data = [self.data_joints_angles[trial]]
            title = f"Trial {trial}"
        
        # Create an empty confusion matrix with the joint angles as columns and rows
        correlation_results = pd.DataFrame(columns=['trial', 'joints', 'correlation'])

        for i,d in enumerate(data) :
            for a1, a2 in self.angles_combinations:
                #compute correlation
                correlation_results.loc[len(correlation_results)] = ({'trial': i, 'joints': f'{a1}_{a2}', 'correlation': d[a1].corr(d[a2], method=type)})

        if plot :
            fig = self._plot_metric(correlation_results, 'joints', 'correlation',
                                    f'Correlation coefficient ({type})', 'Correlation', title)
            fig.axes[0].set_ylim(-1.05, 1.05)
            plt.show()

        return correlation_results
    
    @_styled
    def compute_angle_ratio(self, trial=None, plot=False):
        """
        Compute the ratio of joint angles at the time of maximum end-effector velocity.

        Parameters:
            trial : int, optional
                The index of the trial to compute the angle ratio for. If None, computes for all trials.
                If -1, computes for the mean of all trials. Default is None.
            plot : bool, optional
                If True, plots the angle ratios. Default is False.
        
        Returns:
            pd.DataFrame
                A DataFrame containing the trial index, joint pairs, and their corresponding angle ratios.
        
        Raises:
            ValueError
                If end-effector data is not available or if the trial index is out of range.
       
        Notes:
            The angle ratio is computed as the ratio of the angles of two joints at the time point where the end-effector velocity is maximum.
            If the angle of the second joint is zero, the ratio is set to NaN.
        """
        
        if not self.end_effector:
            raise ValueError("This metric can only be computed if end-effector data is available.")
        if trial == None:
            data = self.get_data_joints_angles()
            title = "All trials"
        elif trial >= len(self.data_joints_angles) or trial < -1:
            raise ValueError(f"Trial index {trial} out of range. Only {len(self.data_joints_angles)} trials available.")
        elif trial == -1:
            data = [self.get_mean_data()]
            title = "Mean of all trials"
        else:
            data = [self.data_joints_angles[trial]]
            title = f"Trial {trial}"

        angle_ratio_results = pd.DataFrame(columns=['trial', 'joints', 'angle_ratio'])

        for i, d in enumerate(data):
            max_vel_time = d['time'][d['ee_velocity'].idxmax()]
            for a1, a2 in self.angles_combinations:
                angle1 = d.loc[d['time'] == max_vel_time, a1].values[0]
                angle2 = d.loc[d['time'] == max_vel_time, a2].values[0]
                angle_ratio = angle1 / angle2 if angle2 != 0 else np.nan
                angle_ratio_results.loc[len(angle_ratio_results)] = {'trial': i, 'joints': f'{a1}_{a2}', 'angle_ratio': angle_ratio}

        if plot:
            self._plot_metric(angle_ratio_results, 'joints', 'angle_ratio', 'Angle ratio',
                              'Angle ratio at peak end-effector velocity', title)
            plt.show()

        return angle_ratio_results
    
 
    
    @_styled
    def compute_temporal_coordination_index(self, trial=None, plot=False):
        """
        Compute the Temporal Coordination Index (TCI) for the given trial(s).
        This metric calculates the time difference between the start of the end-effector movement
        and the start of each joint's movement. The start of the movement is defined as the point
        where the velocity exceeds 5% of its maximum value.
        
        Parameters:
            trial : int, optional
                The index of the trial to compute the TCI for. If None, computes TCI for all trials. If -1, computes TCI for the mean of all trials. Default is None.
            plot : bool, optional
                If True, plots the TCI results using a bar plot. Default is False.

        Returns:
            tci_results : pandas.DataFrame
                A DataFrame containing the TCI results with columns 'trial', 'joints', and 'tci'.
        
        Raises:
            ValueError
                If end-effector data is not available. If the trial index is out of range.
        """
        
        if not self.end_effector:
            raise ValueError("This metric can only be computed if end-effector data is available.")
        if trial == None:
            data = self.get_data_joints_angles()
            title = "All trials"
        elif trial >= len(self.data_joints_angles) or trial < -1:
            raise ValueError(f"Trial index {trial} out of range. Only {len(self.data_joints_angles)} trials available.")
        elif trial == -1:
            data = [self.get_mean_data()]
            title = "Mean of all trials"
        else:
            data = [self.data_joints_angles[trial]]
            title = f"Trial {trial}"

        # Create an empty confusion matrix with the joint angles as columns and rows    
        tci_results = pd.DataFrame(columns=['trial', 'joints', 'tci'])
        for i,d in enumerate(data) :
            #get start of the movement as 5% of the maximum velocity of the end-effector
            start_of_movement1 = d[(d['ee_velocity'] > 0.05 * d['ee_velocity'].max())]['time'].head(1)
            
            for a in self.list_name_angles:
                #find the start of joint movement as 5% of the maximum velocity of the joint
                start_joint = d[(d[a+'_velocity'] < 0.05 * d[a+'_velocity'].max())]['time'].head(1)
                #Compute the TCI
                tci_results.loc[len(tci_results)] = ({'trial': i, 'joints': f'{a}', 'tci': start_joint.values[0] - start_of_movement1.values[0]})
        if plot:
            self._plot_metric(tci_results, 'joints', 'tci', 'TCI (s)', 'Temporal Coordination Index',
                              title, per="joint")
            plt.show()

        return tci_results
    
    @_styled
    def compute_zero_crossing(self, trial=None, plot=False):
            """
            Compute the zero crossing time delay for joint angles.
            
            This method calculates the time delay between the start of movement and the 
            deactivation time for each joint angle. The start of movement is defined as 
            the time when the end-effector velocity exceeds 5% of its maximum value. The 
            deactivation time for each joint is defined as the time when the joint's 
            velocity drops below 5% of its maximum value.

            Parameters:
                trial : int, optional
                    The index of the trial to compute the zero crossing for. If None, computes for all trials. If -1, computes for the mean of all trials. Defaults to None.
                plot : bool, optional
                    If True, plots the zero crossing time delay for each joint. Defaults to False.
            
            Returns:
                pd.DataFrame: A DataFrame containing the zero crossing time delay for each joint 
                          in each trial. The DataFrame has columns 'trial', 'joints', and 
                          'zero_crossing'.

            Raises:
                ValueError: If end-effector data is not available or if the trial index is out of range.
            """
            
            if not self.end_effector:
                raise ValueError("This metric can only be computed if end-effector data is available.")
            if trial == None:
                data = self.get_data_joints_angles()
                title = "All trials"
            elif trial >= len(self.data_joints_angles) or trial < -1:
                raise ValueError(f"Trial index {trial} out of range. Only {len(self.data_joints_angles)} trials available.")
            elif trial == -1:
                data = [self.get_mean_data()]
                title = "Mean of all trials"
            else:
                data = [self.data_joints_angles[trial]]
                title = f"Trial {trial}"

            zero_crossing_results = pd.DataFrame(columns=['trial', 'joints', 'zero_crossing'])

            for i, d in enumerate(data):
                start_of_movement = d[(d['ee_velocity'] > 0.05 * d['ee_velocity'].max())]['time'].head(1).values[0]
                for a in self.list_name_angles:
                    deactivation_time = d[(d[f'{a}_velocity'] < 0.05 * d[f'{a}_velocity'].max())]['time'].tail(1).values[0]
                    zero_crossing_results.loc[len(zero_crossing_results)] = {'trial': i, 'joints': a, 'zero_crossing': deactivation_time - start_of_movement}

            if plot:
                self._plot_metric(zero_crossing_results, 'joints', 'zero_crossing', 'Time delay (s)',
                                  'Zero-crossing time delay', title, per="joint")
                plt.show()

            return zero_crossing_results
    
    @_styled
    def compute_dynamic_time_warping(self, trial=None, plot=False):
        """
        Compute the Dynamic Time Warping (DTW) distance between joint angles for a given trial or all trials.

        Parameters:
            trial : int, optional
                The index of the trial to compute DTW for. If None, computes DTW for all trials. If -1, computes DTW for the mean of all trials. Defaults to None.
            plot : bool, optional
                If True, plots the DTW results. Defaults to False.

        Returns:
            pd.DataFrame: A DataFrame containing the DTW results with columns 'trial', 'joints', and 'dtw'.
        
        Raises:
            ValueError: If the trial index is out of range.
        
        Notes:
            - The DTW distance is computed for each combination of joint angles.
            - If plot is True, a bar plot of the DTW results is displayed.
        """
        
        if trial == None:
            data = self.get_data_joints_angles()
            title = "All trials"
        elif trial >= len(self.data_joints_angles) or trial < -1:
            raise ValueError(f"Trial index {trial} out of range. Only {len(self.data_joints_angles)} trials available.")
        elif trial == -1:
            data = [self.get_mean_data()]
            title = "Mean of all trials"
        else:
            data = [self.data_joints_angles[trial]]
            title = f"Trial {trial}"
        
        # Create an empty confusion matrix with the joint angles as columns and rows
        dtw_results = pd.DataFrame(columns=['trial', 'joints', 'dtw'])

        for i,d in enumerate(data) :
            for a1, a2 in self.angles_combinations:
                #compute DTW
                dtw_results.loc[len(dtw_results)] = ({'trial': i, 'joints': f'{a1}_{a2}', 'dtw': fastdtw(d[a1], d[a2])[0]})

        if plot:
            self._plot_metric(dtw_results, 'joints', 'dtw', 'DTW distance (rad)', 'Dynamic Time Warping', title)
            plt.show()
        
        return dtw_results
    
    @_styled
    def compute_jcvpca(self, coord_metric, plot=True, n_pca=None, standardize=False):
        """
        Compute the Joint Contribution Variation based on PCA (JcvPCA) between two datasets
        (Dubois et al., PLOS ONE 2025, https://doi.org/10.1371/journal.pone.0325792).

        This dataset is the reference (A). A PCA is computed on A, the second dataset (B) is
        projected in the PC space of A, and a PCA is computed on the projected data. Expressing
        these PCs back in joint space gives the Joint Reprojection Weights (JRW) of B, which are
        compared with the absolute PC weights of A.

        Parameters:
            coord_metric : CoordinationMetrics
                The second dataset (B). It must contain the same joints as this dataset.
            plot : bool, optional
                If True, the function will generate and display plots of the results. Default is True.
            n_pca : int, optional
                Number of principal components to compute (1 <= n_pca <= number of joints).
                If None, it defaults to the number of degrees of freedom (self.n_dof).
            standardize : bool, optional
                If False (default, as in the article), joint angles are only centered before PCA.
                If True, each joint of A is also scaled to unit variance, and the same scaling
                (from A) is applied to B before projection.

        Returns:
            subspaceA : numpy.ndarray, shape (n_pca, n_dof)
                The PCs of the reference dataset (one PC per row).
            res : numpy.ndarray, shape (n_pca, n_dof)
                The Joint Reprojection Weights of the second dataset (absolute values).
            sub : numpy.ndarray, shape (n_pca, n_dof)
                The JcvPCA: res - |subspaceA|. Positive values mean that the joint contributes
                more to the PC in the second dataset than in the reference.

        Notes:
            The JcvPCA weighted by the explained variance of each PC of A is stored in
            ``self.jcvpca_weighted`` (shape (n_pca, n_dof)), and the explained variance
            ratios of A in ``self.jcvpca_explained_variance``.
        """
        if n_pca is None:
            n_pca = self.n_dof
        if not 1 <= n_pca <= self.n_dof:
            raise ValueError(f"n_pca must be between 1 and {self.n_dof} (number of joints), got {n_pca}.")
        missing = set(self.list_name_angles) - set(coord_metric.get_list_name_angles())
        if missing:
            raise ValueError(f"Joints {sorted(missing)} are missing from dataset '{coord_metric.get_name()}'.")

        angles = list(self.list_name_angles)
        dataA = self.get_concatenate_data()[angles].to_numpy(dtype=float)
        dataB = coord_metric.get_concatenate_data()[angles].to_numpy(dtype=float)
        if standardize:
            scaler = StandardScaler().fit(dataA)
            dataA, dataB = scaler.transform(dataA), scaler.transform(dataB)

        # 1) PCA on dataset A, the reference
        subspaceA, varA = get_pca_frame(dataA, n_components=n_pca)

        # 2) Project dataset B in the PC space of A
        dataB_transformed = np.matmul(dataB, subspaceA.T)

        # 3) PCA on the projected data, with the same number of components
        subspaceB, varB = get_pca_frame(dataB_transformed, n_components=n_pca)

        # 4) Express B's PCs in joint space (Joint Reprojection Weights) and compare with A
        res = np.absolute(np.matmul(subspaceB, subspaceA))
        sub = res - np.absolute(subspaceA)

        # 5) Weight the difference by the explained variance of each PC of A
        res_prop = sub * varA[:, np.newaxis]
        self.jcvpca_weighted = res_prop
        self.jcvpca_explained_variance = varA

        if plot:
            x = np.arange(len(angles))
            colors = self._joint_colors()
            joint_colors = [colors[a] for a in angles]
            fig, ax = plt.subplots(n_pca, 3, squeeze=False, sharey=True, sharex=True,
                                   figsize=(max(9, 3 * (0.8 * len(angles) + 1)), 2.5 * n_pca + 0.9))
            for j in range(n_pca):
                ax[j, 0].bar(x, np.absolute(subspaceA[j, :]), color=joint_colors, width=0.62)
                ax[j, 1].bar(x, res[j, :], color=joint_colors, width=0.62)
                ax[j, 2].bar(x, sub[j, :], width=0.62,
                             color=[_POS_COLOR if v >= 0 else _NEG_COLOR for v in sub[j, :]])
                ax[j, 0].set_ylabel(f"PC{j + 1} ({varA[j]:.0%})", fontweight="bold")
                for k in range(3):
                    ax[j, k].axhline(0, color="#5A5A5A", lw=0.8)
                    ax[j, k].grid(axis="x", visible=False)
            for k in range(3):
                ax[-1, k].set_xticks(x)
                ax[-1, k].set_xticklabels(angles)
                _rotate_if_long(ax[-1, k], max_chars=30)
            ax[0, 0].set_ylim(-1.05, 1.05)
            ax[0, 0].set_title(f"|PC weights|  {self.get_name()}")
            ax[0, 1].set_title(f"Reprojection weights  {coord_metric.get_name()}")
            ax[0, 2].set_title("JcvPCA  (+: used more)")
            _suptitle(fig, "JcvPCA", f"{coord_metric.get_name()} vs {self.get_name()} (reference)"
                      "  ·  PC explained variance in brackets")

            fig2, ax2 = plt.subplots(figsize=(max(5.5, n_pca * (0.55 * len(angles) + 0.8) + 1.5), 3.6))
            width = 0.8 / len(angles)
            for i, a in enumerate(angles):
                ax2.bar(np.arange(n_pca) + (i - (len(angles) - 1) / 2) * width, res_prop[:, i],
                        width=width * 0.92, color=colors[a], label=a)
            ax2.axhline(0, color="#5A5A5A", lw=0.8)
            ax2.set_xticks(np.arange(n_pca))
            ax2.set_xticklabels([f"PC{j + 1} ({varA[j]:.0%})" for j in range(n_pca)])
            ax2.grid(axis="x", visible=False)
            ax2.set_ylabel("JcvPCA × explained variance")
            ax2.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
            _suptitle(fig2, "JcvPCA weighted by explained variance",
                      f"{coord_metric.get_name()} vs {self.get_name()} (reference)")
            plt.show()

        return subspaceA, res, sub
    
    @_styled
    def compute_jsvcrp(self, coord_metric, plot=False, normalize_time=True, n_points=101):
        """
        Compute the Joint Synchronization Variation based on Continuous Relative Phase (JsvCRP)
        between two datasets (Dubois et al., PLOS ONE 2025, https://doi.org/10.1371/journal.pone.0325792).

        For each pair of joints, the JsvCRP is the area between the mean CRP curve of this
        (reference) dataset and the mean CRP curve of ``coord_metric``.

        Parameters:
            coord_metric : CoordinationMetrics
                The second dataset. It must contain the same joints as this dataset.
            plot : bool, optional
                If True, a heatmap of the JsvCRP will be plotted. Default is False.
            normalize_time : bool, optional
                If True (default), each trial is resampled on normalized time (0 to 1, i.e.
                0-100 % of the movement) so that trials and datasets of different durations
                can be compared; the result is then in radians (equivalently, the mean absolute
                CRP difference over the movement). If False, trials are resampled on absolute time
                since movement onset, over the duration common to all trials, and the result
                is in rad.s.
            n_points : int, optional
                Number of samples of the common time grid. Default is 101.

        Returns:
            pd.DataFrame: A symmetric DataFrame (joints x joints) containing the JsvCRP values
            for each pair of joints (0 on the diagonal).

        Notes:
            - CRP is computed with angle and velocity normalized to [-1, 1] in each trial.
            - The mean CRP curve of each dataset is the circular mean across trials, so that
              CRP values that differ by a multiple of 2*pi are treated as identical.
            - The difference between the two mean curves is wrapped to [-pi, pi] before
              taking its absolute value and integrating over time.
        """
        missing = set(self.list_name_angles) - set(coord_metric.get_list_name_angles())
        if missing:
            raise ValueError(f"Joints {sorted(missing)} are missing from dataset '{coord_metric.get_name()}'.")

        trials1 = self.compute_continuous_relative_phase()
        trials2 = coord_metric.compute_continuous_relative_phase()

        def time_axis(d):
            t = d["time"].to_numpy(dtype=float)
            t = t - t[0]
            return t / t[-1] if normalize_time else t

        if normalize_time:
            grid = np.linspace(0.0, 1.0, n_points)
        else:
            t_end = min(time_axis(d)[-1] for d in trials1 + trials2)
            grid = np.linspace(0.0, t_end, n_points)

        def mean_crp(trials, col):
            # Resample each trial on the common grid, then take the circular mean across trials
            resampled = []
            for d in trials:
                valid = d[col].notna().to_numpy()
                t = time_axis(d)[valid]
                crp = d[col].to_numpy(dtype=float)[valid]
                # interpolate on the unwrapped signal to avoid artefacts at +/- pi jumps
                resampled.append(np.interp(grid, t, np.unwrap(crp)))
            resampled = np.vstack(resampled)
            return np.angle(np.mean(np.exp(1j * resampled), axis=0))

        res_jsvcrp = pd.DataFrame(0.0, index=list(self.list_name_angles), columns=list(self.list_name_angles))
        self.mean_crp_curves = {}
        for a1, a2 in self.angles_combinations:
            col = 'CRP_' + a1 + '_' + a2
            m1 = mean_crp(trials1, col)
            m2 = mean_crp(trials2, col)
            self.mean_crp_curves[(a1, a2)] = (grid, m1, m2)
            diff = np.angle(np.exp(1j * (m1 - m2)))  # wrap to [-pi, pi]
            jsvcrp = _trapezoid(np.abs(diff), grid)
            res_jsvcrp.loc[a1, a2] = jsvcrp
            res_jsvcrp.loc[a2, a1] = jsvcrp

        if plot:
            names = list(self.list_name_angles)
            # lower triangle without the (empty) diagonal: rows joints 2..n, columns joints 1..n-1
            mat = res_jsvcrp.loc[names[1:], names[:-1]].astype(float)
            mask = np.triu(np.ones_like(mat, dtype=bool), k=1)
            unit = 'rad' if normalize_time else 'rad.s'
            size = 1.05 * len(mat) + 1.6
            fig, ax = plt.subplots(figsize=(size + 1.3, size))
            sns.heatmap(data=mat, ax=ax, mask=mask, annot=True, fmt=".2f", cmap="rocket_r", vmin=0,
                        square=True, linewidths=2, linecolor="white",
                        cbar_kws={"label": f"JsvCRP ({unit})", "shrink": 0.8})
            ax.grid(False)
            ax.tick_params(left=False, bottom=False)
            ax.set_xlabel("")
            ax.set_ylabel("")
            _suptitle(fig, "JsvCRP", f"{coord_metric.get_name()} vs {self.get_name()} (reference)")
            plt.show()

        return res_jsvcrp

   
    #%% Getter functions 

    def get_data_joints_angles(self):
        """
        Getter function for the data_joints_angles attribute.

        This function returns the data_joints_angles attribute.

        Returns:
            list: A list of DataFrames containing joint angle data.
        """
        return self.data_joints_angles

    def get_n_dof(self):
        """
        Getter function for the n_dof attribute.

        This function returns the n_dof attribute.
       
        Returns:
            int: The number of degrees of freedom.
        """
        return self.n_dof
    
    def get_name(self):
        """
        Getter function for the name attribute.

        This function returns the name attribute.

        Returns:
            str: The name of the dataset instance.
        """
        return self.name

    def get_list_name_angles(self):
        """
        Getter function for the list_name_angles attribute.

        This function returns the list_name_angles attribute.

        Returns:
            list: A list containing the names of the angles.
        """
        return self.list_name_angles

    def get_list_name_velocities(self):
        """
        Getter function for the list_name_velocities attribute.

        This function returns the list_name_velocities attribute.

        Returns:
            list: A list containing the names of the velocities of the angles.
        """
        return self.list_name_velocities
    
    def get_angles_combinations(self):
        """
        Getter function for the angles_combinations attribute.

        This function returns the angles_combinations attribute.

        Returns:
            list: A list containing all possible combinations of angles.
        """
        return self.angles_combinations 
    
    def get_mean_data(self):
        """
        Returns the mean of the data for all trials.

        Returns:
            DataFrame: A DataFrame containing the mean of the data for all trials.
        """
        return pd.concat(self.data_joints_angles).groupby('time').mean().reset_index()
    
    def get_concatenate_data(self):
        """
        Concatenate all joints data in a single DataFrame.

        Returns:
            DataFrame: A DataFrame containing all joints data.
        """
        return pd.concat(self.data_joints_angles)