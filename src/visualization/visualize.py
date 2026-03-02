import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
from pathlib import Path
import sys
from shutil import rmtree
from os import mkdir

INTERACTIVE = hasattr(sys, "ps1")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

interim_path = DATA_DIR / "interim"
part3_figures = FIGURES_DIR / "part3"

if part3_figures.exists():
    rmtree(part3_figures)

mkdir(part3_figures)

# --------------------------------------------------------------
# Load data
# --------------------------------------------------------------

df: pd.DataFrame = pd.read_pickle(interim_path / "01_data_processed.pkl")

# --------------------------------------------------------------
# Plot single columns
# --------------------------------------------------------------

set_df = df[df["set"] == 1]
plt.plot(set_df["acc_y"])
if INTERACTIVE:
    plt.show()
plt.close()
plt.plot(set_df["acc_y"].reset_index(drop=True))
if INTERACTIVE:
    plt.show()
plt.close()

# --------------------------------------------------------------
# Plot all exercises
# --------------------------------------------------------------

for label in df["label"].unique():
    label_df = df[df["label"] == label]
    fig, ax = plt.subplots()
    plt.plot(label_df["acc_y"].reset_index(drop=True), label=label)
    plt.legend()
    if INTERACTIVE:
        plt.show()
    plt.close()

for label in df["label"].unique():
    label_df = df[df["label"] == label]
    fig, ax = plt.subplots()
    plt.plot(label_df[:100]["acc_y"].reset_index(drop=True), label=label)
    plt.legend()
    if INTERACTIVE:
        plt.show()
    plt.close()

# --------------------------------------------------------------
# Adjust plot settings
# --------------------------------------------------------------

mpl.style.use("seaborn-v0_8-deep")  # type: ignore
mpl.rcParams["figure.figsize"] = (20, 5)
mpl.rcParams["figure.dpi"] = 100

# --------------------------------------------------------------
# Compare medium vs. heavy sets
# --------------------------------------------------------------

category_df = df.query("label == 'squat'").query("participant == 'A'").reset_index()

fig, ax = plt.subplots()
category_df.groupby(["category"])["acc_y"].plot()
ax.set_xlabel("samples")
ax.set_ylabel("acc_y")
plt.legend()
if INTERACTIVE:
    plt.show()
plt.close()

# --------------------------------------------------------------
# Compare participants
# --------------------------------------------------------------

participant_df = df.query("label == 'bench'").sort_values("participant").reset_index()

fig, ax = plt.subplots()
participant_df.groupby(["participant"])["acc_y"].plot()
ax.set_xlabel("samples")
ax.set_ylabel("acc_y")
plt.legend()
if INTERACTIVE:
    plt.show()
plt.close()

# --------------------------------------------------------------
# Plot multiple axis
# --------------------------------------------------------------

label = "squat"
participant = "A"
all_axis_df = (
    df.query(f"label == '{label}'")
    .query(f"participant == '{participant}'")
    .reset_index()
)

fig, ax = plt.subplots()
all_axis_df[["acc_x", "acc_y", "acc_z"]].plot(ax=ax)
ax.set_xlabel("samples")
ax.set_ylabel("acc")
plt.legend()
if INTERACTIVE:
    plt.show()
plt.close()


# --------------------------------------------------------------
# Create a loop to plot all combinations per sensor
# --------------------------------------------------------------

labels = df["label"].unique()
participants = df["participant"].unique()

for sensor in ["acc", "gyr"]:
    for label in labels:
        for participant in participants:
            all_axis_df = (
                df.query(f"label == '{label}'")
                .query(f"participant == '{participant}'")
                .reset_index()
            )

            if all_axis_df.empty:
                continue

            fig, ax = plt.subplots()
            all_axis_df[[f"{sensor}_x", f"{sensor}_y", f"{sensor}_z"]].plot(ax=ax)
            ax.set_xlabel("samples")
            ax.set_ylabel(f"{sensor}")
            plt.title(f"{sensor} - {label} - {participant}".title())
            plt.legend()
            if INTERACTIVE:
                plt.show()
            plt.close()

# --------------------------------------------------------------
# Combine plots in one figure
# --------------------------------------------------------------

label = "squat"
participant = "A"
combined_plot_df = (
    df.query(f"label == '{label}'")
    .query(f"participant == '{participant}'")
    .reset_index()
)

fig, ax = plt.subplots(nrows=2, sharex=True, figsize=(20, 10))
combined_plot_df[["acc_x", "acc_y", "acc_z"]].plot(ax=ax[0])
combined_plot_df[["gyr_x", "gyr_y", "gyr_z"]].plot(ax=ax[1])
ax[0].set_xlabel("samples")
ax[0].set_ylabel("acc")
ax[1].set_ylabel("gyr")
ax[0].legend(
    loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3, fancybox=True, shadow=True
)
ax[1].legend(
    loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3, fancybox=True, shadow=True
)
if INTERACTIVE:
    plt.show()
plt.close()

# --------------------------------------------------------------
# Loop over all combinations and export for both sensors
# --------------------------------------------------------------

for label in labels:
    for participant in participants:
        combined_plot_df = (
            df.query(f"label == '{label}'")
            .query(f"participant == '{participant}'")
            .reset_index()
        )

        print(f"{label.title()} ({participant})")

        if combined_plot_df.empty:
            continue

        fig, ax = plt.subplots(nrows=2, sharex=True, figsize=(20, 10))
        combined_plot_df[["acc_x", "acc_y", "acc_z"]].plot(ax=ax[0])
        combined_plot_df[["gyr_x", "gyr_y", "gyr_z"]].plot(ax=ax[1])
        ax[0].set_xlabel("samples")
        ax[0].set_ylabel("acc")
        ax[1].set_ylabel("gyr")
        ax[0].legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 1.15),
            ncol=3,
            fancybox=True,
            shadow=True,
        )
        ax[1].legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 1.15),
            ncol=3,
            fancybox=True,
            shadow=True,
        )
        plt.savefig(part3_figures / f"{label.title()} ({participant}).png")
        if INTERACTIVE:
            plt.show()
        plt.close()
