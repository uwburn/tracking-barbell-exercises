import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math
import scipy
from matplotlib.axes import Axes
from typing import List, cast
from sklearn.neighbors import LocalOutlierFactor
from pathlib import Path
import sys
from shutil import rmtree
from os import mkdir

INTERACTIVE = hasattr(sys, "ps1")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

interim_path = DATA_DIR / "interim"
part4_figures = FIGURES_DIR / "part4"

if part4_figures.exists():
    rmtree(part4_figures)

mkdir(part4_figures)

# --------------------------------------------------------------
# Load data
# --------------------------------------------------------------

df = pd.read_pickle(interim_path / "01_data_processed.pkl")
outlier_columns = list(df.columns[:6])

# --------------------------------------------------------------
# Plotting outliers
# --------------------------------------------------------------

plt.style.use("fivethirtyeight")
plt.rcParams["figure.figsize"] = (20, 5)
plt.rcParams["figure.dpi"] = 100


def plot_boxplots_by_label(
    dataset: pd.DataFrame, columns: List[str], figsize=(20, 10), name=None, save=False
) -> None:
    labels = sorted(dataset["label"].dropna().unique())
    fig, axes = plt.subplots(1, len(columns), figsize=figsize)
    axes_list: List[Axes]
    if isinstance(axes, np.ndarray):
        axes_list = [cast(Axes, ax) for ax in axes.ravel().tolist()]
    else:
        axes_list = [cast(Axes, axes)]

    for ax, col in zip(axes_list, columns):
        values = []
        for label in labels:
            subset = dataset.loc[dataset["label"] == label, [col]]
            series = cast(pd.Series, subset[col]).dropna()
            values.append(series.to_numpy())
        ax.boxplot(values, labels=labels)
        ax.set_title(col)
        ax.set_xlabel("label")
        ax.set_ylabel("value")

    fig.tight_layout()
    if INTERACTIVE:
        plt.show()
    if save:
        plt.savefig(part4_figures / f"{name} boxplot.png")
    plt.close()


def plot_histograms_by_label(
    dataset: pd.DataFrame, columns: List[str], figsize=(20, 20), name=None, save=False
) -> None:
    labels = sorted(dataset["label"].dropna().unique())
    fig, axes = plt.subplots(len(columns), 1, figsize=figsize)
    axes_list: List[Axes]
    if isinstance(axes, np.ndarray):
        axes_list = [cast(Axes, ax) for ax in axes.ravel().tolist()]
    else:
        axes_list = [cast(Axes, axes)]

    for ax, col in zip(axes_list, columns):
        for label in labels:
            subset = dataset.loc[dataset["label"] == label, [col]]
            series = cast(pd.Series, subset[col]).dropna()
            values = series.to_numpy()
            ax.hist(values, bins=30, alpha=0.4, label=label)
        ax.set_title(col)
        ax.legend()

    fig.tight_layout()
    if INTERACTIVE:
        plt.show()
    if save:
        plt.savefig(part4_figures / f"{name} distribution.png")
    plt.close()


plot_boxplots_by_label(df, ["acc_x"])
plot_boxplots_by_label(df, outlier_columns[:3], name="Acc", save=True)
plot_boxplots_by_label(df, outlier_columns[3:], name="Gyr", save=True)

# --------------------------------------------------------------
# Interquartile range (distribution based)
# --------------------------------------------------------------

# Insert IQR functions


def plot_binary_outliers(
    dataset, col, outlier_col, reset_index, name=None, save_file=False
):
    """Plot outliers in case of a binary outlier score. Here, the col specifies the real data
    column and outlier_col the columns with a binary value (outlier or not).

    Args:
        dataset (pd.DataFrame): The dataset
        col (string): Column that you want to plot
        outlier_col (string): Outlier column marked with true/false
        reset_index (bool): whether to reset the index for plotting
    """

    # Taken from: https://github.com/mhoogen/ML4QS/blob/master/Python3Code/util/VisualizeDataset.py

    dataset = dataset.dropna(axis=0, subset=[col, outlier_col])
    dataset[outlier_col] = dataset[outlier_col].astype("bool")

    if reset_index:
        dataset = dataset.reset_index()

    fig, ax = plt.subplots()

    plt.xlabel("samples")
    plt.ylabel("value")

    # Plot non outliers in default color
    ax.plot(
        dataset.index[~dataset[outlier_col]],
        dataset[col][~dataset[outlier_col]],
        "+",
    )
    # Plot data points that are outliers in red
    ax.plot(
        dataset.index[dataset[outlier_col]],
        dataset[col][dataset[outlier_col]],
        "r+",
    )

    plt.legend(
        ["outlier " + col, "no outlier " + col],
        loc="upper center",
        ncol=2,
        fancybox=True,
        shadow=True,
    )
    if save_file:
        plt.savefig(part4_figures / f"{name}.png")
    if INTERACTIVE:
        plt.show()
    plt.close()


def mark_outliers_iqr(dataset, col):
    """Function to mark values as outliers using the IQR method.

    Args:
        dataset (pd.DataFrame): The dataset
        col (string): The column you want apply outlier detection to

    Returns:
        pd.DataFrame: The original dataframe with an extra boolean column
        indicating whether the value is an outlier or not.
    """

    dataset = dataset.copy()

    Q1 = dataset[col].quantile(0.25)
    Q3 = dataset[col].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    dataset[col + "_outlier"] = (dataset[col] < lower_bound) | (
        dataset[col] > upper_bound
    )

    return dataset


# Plot a single column

col = "acc_x"
dataset = mark_outliers_iqr(df, col)
plot_binary_outliers(dataset, "acc_x", "acc_x_outlier", True)

# Loop over all columns

for col in outlier_columns:
    dataset = mark_outliers_iqr(df, col)
    plot_binary_outliers(dataset, col, f"{col}_outlier", True)

# --------------------------------------------------------------
# Chauvenets criteron (distribution based)
# --------------------------------------------------------------

# Check for normal distribution

plot_histograms_by_label(df, outlier_columns[:3], name="Acc", save=True)
plot_histograms_by_label(df, outlier_columns[3:], name="Gyr", save=True)

# Insert Chauvenet's function


def mark_outliers_chauvenet(dataset, col, C=2):
    """Finds outliers in the specified column of datatable and adds a binary column with
    the same name extended with '_outlier' that expresses the result per data point.

    Taken from: https://github.com/mhoogen/ML4QS/blob/master/Python3Code/Chapter3/OutlierDetection.py

    Args:
        dataset (pd.DataFrame): The dataset
        col (string): The column you want apply outlier detection to
        C (int, optional): Degree of certainty for the identification of outliers given the assumption
                           of a normal distribution, typicaly between 1 - 10. Defaults to 2.

    Returns:
        pd.DataFrame: The original dataframe with an extra boolean column
        indicating whether the value is an outlier or not.
    """

    dataset = dataset.copy()
    # Compute the mean and standard deviation.
    mean = dataset[col].mean()
    std = dataset[col].std()
    N = len(dataset.index)
    criterion = 1.0 / (C * N)

    # Consider the deviation for the data points.
    deviation = abs(dataset[col] - mean) / std

    # Express the upper and lower bounds.
    low = -deviation / math.sqrt(C)
    high = deviation / math.sqrt(C)
    prob = []
    mask = []

    # Pass all rows in the dataset.
    for i in range(0, len(dataset.index)):
        # Determine the probability of observing the point
        prob.append(
            1.0 - 0.5 * (scipy.special.erf(high[i]) - scipy.special.erf(low[i]))
        )
        # And mark as an outlier when the probability is below our criterion.
        mask.append(prob[i] < criterion)
    dataset[col + "_outlier"] = mask
    return dataset


# Loop over all columns

for col in outlier_columns:
    dataset = mark_outliers_chauvenet(df, col)
    plot_binary_outliers(dataset, col, f"{col}_outlier", True)

# --------------------------------------------------------------
# Local outlier factor (distance based)
# --------------------------------------------------------------

# Insert LOF function


def mark_outliers_lof(dataset, columns, n=20):
    """Mark values as outliers using LOF

    Args:
        dataset (pd.DataFrame): The dataset
        col (string): The column you want apply outlier detection to
        n (int, optional): n_neighbors. Defaults to 20.

    Returns:
        pd.DataFrame: The original dataframe with an extra boolean column
        indicating whether the value is an outlier or not.
    """

    dataset = dataset.copy()

    lof = LocalOutlierFactor(n_neighbors=n)
    data = dataset[columns]
    outliers = lof.fit_predict(data)
    X_scores = lof.negative_outlier_factor_

    dataset["outlier_lof"] = outliers == -1
    return dataset, outliers, X_scores


# Loop over all columns

dataset, outliers, X_scores = mark_outliers_lof(df, outlier_columns)
for col in outlier_columns:
    plot_binary_outliers(dataset, col, "outlier_lof", True)

# --------------------------------------------------------------
# Check outliers grouped by label
# --------------------------------------------------------------

for label, group in df.groupby("label"):
    for col in outlier_columns:
        ct = col.title().replace("_", " ")
        dataset = mark_outliers_iqr(group, col)
        plot_binary_outliers(
            dataset, col, f"{col}_outlier", True, f"{label.title()} {ct} IQR", True
        )

    for col in outlier_columns:
        ct = col.title().replace("_", " ")
        dataset = mark_outliers_chauvenet(group, col)
        plot_binary_outliers(
            dataset,
            col,
            f"{col}_outlier",
            True,
            f"{label.title()} {ct} Chauvenet",
            True,
        )

    dataset, outliers, X_scores = mark_outliers_lof(
        df[df["label"] == label], outlier_columns
    )
    for col in outlier_columns:
        ct = col.title().replace("_", " ")
        plot_binary_outliers(
            dataset, col, "outlier_lof", True, f"{label.title()} {ct} LOF", True
        )

# --------------------------------------------------------------
# Choose method and deal with outliers
# --------------------------------------------------------------

# Test on single column

col = "gyr_z"
dataset = mark_outliers_chauvenet(df, col)
dataset[dataset[f"{col}_outlier"]]
dataset.loc[dataset[f"{col}_outlier"], col] = np.nan


# Create a loop

outliers_removed_df = df.copy()
for col in outlier_columns:
    for label, group in df.groupby("label"):
        dataset = mark_outliers_chauvenet(group.copy(), col)
        mask = dataset[f"{col}_outlier"]
        dataset.loc[mask, col] = np.nan
        outliers_removed_df.loc[mask.index, col] = dataset[col].values
        print(
            f"Removed {mask.sum()} samples for column {col} with label {label} by Chauvenet's criterion"
        )

# --------------------------------------------------------------
# Export new dataframe
# --------------------------------------------------------------

outliers_removed_df.to_pickle(interim_path / "02_outliers_removed_chauvenets.pkl")
