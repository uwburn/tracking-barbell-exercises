import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.features.DataTransformation import LowPassFilter

from scipy.signal import argrelextrema
from sklearn.metrics import mean_absolute_error
from pathlib import Path
import sys
from shutil import rmtree
from os import mkdir

INTERACTIVE = hasattr(sys, "ps1")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

interim_path = DATA_DIR / "interim"
part7_figures = FIGURES_DIR / "part7"

if part7_figures.exists():
    rmtree(part7_figures)

mkdir(part7_figures)

# --------------------------------------------------------------
# Global options
# --------------------------------------------------------------

pd.options.mode.chained_assignment = None

# Plot settings
plt.style.use("fivethirtyeight")
plt.rcParams["figure.figsize"] = (20, 5)
plt.rcParams["figure.dpi"] = 100
plt.rcParams["lines.linewidth"] = 2

# --------------------------------------------------------------
# Load data
# --------------------------------------------------------------

df = pd.read_pickle(interim_path / "01_data_processed.pkl")
df = df[df["label"] != "rest"]

acc_r = df["acc_x"] ** 2 + df["acc_y"] ** 2 + df["acc_z"] ** 2
gyr_r = df["gyr_x"] ** 2 + df["gyr_y"] ** 2 + df["gyr_z"] ** 2
df["acc_r"] = np.sqrt(acc_r)
df["gyr_r"] = np.sqrt(gyr_r)

# --------------------------------------------------------------
# Split data
# --------------------------------------------------------------

bench_df = df[df["label"] == "bench"]
squat_df = df[df["label"] == "squat"]
row_df = df[df["label"] == "row"]
ohp_df = df[df["label"] == "ohp"]
dead_df = df[df["label"] == "dead"]

feature_cols = ["acc_x", "acc_y", "acc_z", "acc_r", "gyr_x", "gyr_y", "gyr_z", "gyr_r"]

# --------------------------------------------------------------
# Visualize data to identify patterns
# --------------------------------------------------------------

for k, group in df.groupby(["label", "set"]):
    label, set_id = k

    print(f"Set {int(set_id)} - {label}")
    fig, ax = plt.subplots(8, 1, sharex=True, figsize=(20, 10))
    for i, f in enumerate(feature_cols):
        ax[i].plot(group[f])
        ax[i].set_ylabel(f.replace("_", " ").title())
    ax[0].set_title(f"Set {int(set_id)} - {label}", loc="center")
    plt.tight_layout()
    plt.savefig(part7_figures / f"{label.title()} - Set {int(set_id)}.png")
    if INTERACTIVE:
        plt.show()
    plt.close()


# --------------------------------------------------------------
# Configure LowPassFilter
# --------------------------------------------------------------

df_lowpass = pd.DataFrame()
LowPass = LowPassFilter()

fs = 1000 / 200
order = 10

# --------------------------------------------------------------
# Apply and tweak LowPassFilter
# --------------------------------------------------------------

feature_cols = ["acc_x", "acc_y", "acc_z", "acc_r", "gyr_x", "gyr_y", "gyr_z", "gyr_r"]
cutoffs = {"bench": 0.4, "squat": 0.35, "row": 0.6, "ohp": 0.35, "dead": 0.4}

for k, group in df.groupby(["label", "set"]):
    label, set_id = k

    group_copy = group.copy()

    for col in feature_cols:
        lp_col = f"{col}_lowpass"

        group_copy[lp_col] = LowPass.low_pass_filter(
            group, col, fs, cutoffs[label], order
        )[lp_col]

    df_lowpass = pd.concat([df_lowpass, group_copy])

for k, group in df_lowpass.groupby(["label", "set"]):
    label, set_id = k

    print(f"Set {int(set_id)} - {label}")
    fig, ax = plt.subplots(8, 1, sharex=True, figsize=(20, 10))
    for i, f in enumerate(feature_cols):
        ax[i].plot(group[f"{f}_lowpass"])
        ax[i].set_ylabel(f.replace("_", " ").title())
    ax[0].set_title(f"Set {int(set_id)} - {label} (low pass)", loc="center")
    plt.tight_layout()
    plt.savefig(part7_figures / f"{label.title()} - Set {int(set_id)} lowpass.png")
    if INTERACTIVE:
        plt.show()
    plt.close()

# --------------------------------------------------------------
# Create function to count repetitions
# --------------------------------------------------------------


def count_repetitions(dataset, cutoff=0.4, order=10, col="acc_r"):
    lp_col = f"{col}_lowpass"
    lp_dataset = LowPass.low_pass_filter(dataset, col, fs, cutoff, order)
    indexes = argrelextrema(lp_dataset[lp_col].values, np.greater)
    peaks = lp_dataset.iloc[indexes]

    set_id = dataset["set"].iloc[0]
    exercise = dataset["label"].iloc[0].title()
    category = dataset["category"].iloc[0].title()
    title = f"Set {int(set_id)} - {category} {exercise}: {len(peaks)} reps"

    print(title)

    fig, ax = plt.subplots()
    ax.plot(lp_dataset[lp_col])
    ax.plot(peaks[lp_col], "o", color="red")
    ax.set_ylabel(f"{lp_col}")
    plt.title(title)
    plt.savefig(part7_figures / f"{exercise} - Set {int(set_id)} peaks.png")
    if INTERACTIVE:
        plt.show()
    plt.close()

    return len(peaks)


cols = {
    "bench": "acc_r",
    "squat": "acc_r",
    "row": "gyr_x",
    "ohp": "acc_r",
    "dead": "acc_r",
}

# --------------------------------------------------------------
# Create benchmark dataframe
# --------------------------------------------------------------

df["reps"] = df["category"].apply(lambda c: 5 if c == "heavy" else 10)
rep_df = df.groupby(["label", "category", "set"])["reps"].first().reset_index()
rep_df["reps_pred"] = 0

for i, row in rep_df.iterrows():
    test_df = df
    test_df = test_df[test_df["label"] == row["label"]]
    test_df = test_df[test_df["category"] == row["category"]]
    test_df = test_df[test_df["set"] == row["set"]]

    cutoff = cutoffs[row["label"]]
    col = cols[row["label"]]

    reps_pred = count_repetitions(test_df, cutoff=cutoff, col=col)

    rep_df.loc[i, "reps_pred"] = reps_pred


# --------------------------------------------------------------
# Evaluate the results
# --------------------------------------------------------------

error = mean_absolute_error(rep_df["reps"], rep_df["reps_pred"]).round(2)
rep_df.groupby(["label", "category"])[["reps", "reps_pred"]].mean().plot.bar()
plt.savefig(part7_figures / "Reps counting.png")
if INTERACTIVE:
    plt.show()
plt.close()
