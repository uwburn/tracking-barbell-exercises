import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.features.DataTransformation import LowPassFilter, PrincipalComponentAnalysis
from src.features.TemporalAbstraction import NumericalAbstraction
from src.features.FrequencyAbstraction import FourierTransformation
from pathlib import Path
from sklearn.cluster import KMeans
import sys
from shutil import rmtree
from os import mkdir

INTERACTIVE = hasattr(sys, "ps1")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

interim_path = DATA_DIR / "interim"
part5_figures = FIGURES_DIR / "part5"

if part5_figures.exists():
    rmtree(part5_figures)

mkdir(part5_figures)

# --------------------------------------------------------------
# Load data
# --------------------------------------------------------------

df = pd.read_pickle(interim_path / "02_outliers_removed_chauvenets.pkl")

predictor_columns = list(df.columns[:6])

plt.style.use("fivethirtyeight")
plt.rcParams["figure.figsize"] = (20, 5)
plt.rcParams["figure.dpi"] = 100

# --------------------------------------------------------------
# Dealing with missing values (imputation)
# --------------------------------------------------------------

df.info()

for col in predictor_columns:
    df[col] = df[col].interpolate()

df.info()

# --------------------------------------------------------------
# Calculating set duration
# --------------------------------------------------------------

df["duration"] = df.groupby("set")["set"].transform(
    lambda g: float((g.index.max() - g.index.min()).total_seconds())
)

mean_set_duration = df.groupby("set")["duration"].first().mean()

# --------------------------------------------------------------
# Butterworth lowpass filter
# --------------------------------------------------------------

df_lowpass = df.copy()
LowPass = LowPassFilter()

fs = 1000 / 200
cutoff = 1.3

for col in predictor_columns:
    df_lowpass = LowPass.low_pass_filter(df_lowpass, col, fs, cutoff)

for set_id, group in df_lowpass.groupby("set"):
    for col in predictor_columns:
        ct = col.title().replace("_", " ")
        fig, ax = plt.subplots(nrows=2, sharex=True, figsize=(20, 10))
        ax[0].plot(group[col].reset_index(drop=True), label=col)
        ax[0].legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 1.15),
            ncol=3,
            fancybox=True,
            shadow=True,
        )
        ax[1].plot(
            group[f"{col}_lowpass"].reset_index(drop=True), label=f"{col}_lowpass"
        )
        ax[1].legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 1.15),
            ncol=3,
            fancybox=True,
            shadow=True,
        )
        if INTERACTIVE:
            plt.show()
        plt.savefig(part5_figures / f"Set {int(set_id)} - {ct} lowpass.png")
        plt.close()

for col in predictor_columns:
    df_lowpass[col] = df_lowpass[f"{col}_lowpass"]
    df_lowpass = df_lowpass.drop(columns=[f"{col}_lowpass"])


# --------------------------------------------------------------
# Principal component analysis PCA
# --------------------------------------------------------------

df_pca = df_lowpass.copy()
PCA = PrincipalComponentAnalysis()

pc_values = PCA.determine_pc_explained_variance(df_pca, predictor_columns)
plt.figure(figsize=(20, 20))
plt.plot(range(1, len(predictor_columns) + 1), pc_values)
plt.xlabel("Principal component number")
plt.ylabel("Explained variance")
if INTERACTIVE:
    plt.show()
plt.savefig(part5_figures / "PCA explained variance.png")
plt.close()

pca_components = 3

df_pca = PCA.apply_pca(df_pca, predictor_columns, pca_components)

pca_columns = list(map(lambda i: f"pca_{i}", range(1, pca_components + 1)))

for set_id, group in df_pca.groupby("set"):
    group[pca_columns].plot()
    plt.tight_layout()
    if INTERACTIVE:
        plt.show()
    plt.savefig(part5_figures / f"Set {int(set_id)} PCA.png")
    plt.close()

# --------------------------------------------------------------
# Sum of squares attributes
# --------------------------------------------------------------

df_square = df_pca.copy()
acc_r = df["acc_x"] ** 2 + df["acc_y"] ** 2 + df["acc_z"] ** 2
gyr_r = df["gyr_x"] ** 2 + df["gyr_y"] ** 2 + df["gyr_z"] ** 2
df_square["acc_r"] = np.sqrt(acc_r)
df_square["gyr_r"] = np.sqrt(gyr_r)

for set_id, group in df_square.groupby("set"):
    group[["acc_r", "gyr_r"]].plot(subplots=True)
    plt.tight_layout()
    if INTERACTIVE:
        plt.show()
    plt.savefig(part5_figures / f"Set {int(set_id)} Squares.png")
    plt.close()

# --------------------------------------------------------------
# Temporal abstraction
# --------------------------------------------------------------

predictor_columns = predictor_columns + ["acc_r", "gyr_r"]
ws = 1000 // 200
aggrs = ["mean", "std"]

df_temporal = df_square.copy()
NumAbs = NumericalAbstraction()

for set_id, group in df_temporal.groupby("set"):
    for col in predictor_columns:
        for aggr in aggrs:
            aggr_col = f"{col}_temp_{aggr}_ws_{ws}"
            dataset = NumAbs.abstract_numerical(group.copy(), [col], ws, aggr)
            df_temporal.loc[dataset.index, aggr_col] = dataset[aggr_col]

for set_id, group in df_temporal.groupby("set"):
    for col in predictor_columns:
        ct = col.title().replace("_", " ")
        plot_cols = [col] + list(map(lambda a: f"{col}_temp_{a}_ws_{ws}", aggrs))
        group[plot_cols].plot(subplots=True)
        plt.tight_layout()
        if INTERACTIVE:
            plt.show()
        plt.savefig(part5_figures / f"Set {int(set_id)} - {ct} rolling.png")
        plt.close()

# --------------------------------------------------------------
# Frequency features
# --------------------------------------------------------------

df_freq = df_temporal.copy()
FreqAbs = FourierTransformation()

fs = 1000 // 200
ws = 2800 // 200
df_freq_cols_set = set(df_freq.columns.to_list())

for set_id, group in df_freq.groupby("set"):
    group = group.reset_index()
    print(f"Applying DFT to set {set_id}")
    dataset = FreqAbs.abstract_frequency(group.copy(), predictor_columns, ws, fs)
    ft_cols = set(dataset.columns.to_list()) - df_freq_cols_set - set([df.index.name])
    ft_cols = list(ft_cols)
    dataset = dataset.set_index(df.index.name)
    df_freq.loc[dataset.index, ft_cols] = dataset[ft_cols]

# --------------------------------------------------------------
# Dealing with overlapping windows
# --------------------------------------------------------------

df_freq = df_freq.dropna()
df_freq = df_freq.iloc[::2]  # Keep every 2nd row

# --------------------------------------------------------------
# Clustering
# --------------------------------------------------------------

df_cluster = df_freq.copy()

cluster_cols = ["acc_x", "acc_y", "acc_z"]
k_values = range(2, 10)
intertias = []

for k in k_values:
    print(f"Testing KMeans with k={k}")
    subset = df_cluster[cluster_cols]
    kmeans = KMeans(k, n_init=20, random_state=0)
    cluster_labels = kmeans.fit_predict(subset)
    intertias.append(kmeans.inertia_)

plt.plot(intertias)
plt.figure(figsize=(20, 20))
plt.plot(k_values, intertias)
plt.xlabel("k")
plt.ylabel("Inertia")
if INTERACTIVE:
    plt.show()
plt.savefig(part5_figures / "KMeans inertia.png")

k = 5
subset = df_cluster[cluster_cols]
kmeans = KMeans(k, n_init=20, random_state=0)
df_cluster["cluster"] = kmeans.fit_predict(subset)

fig = plt.figure(figsize=(15, 15))
ax = fig.add_subplot(projection="3d")
for c, group in df_cluster.groupby("cluster"):
    ax.scatter(group["acc_x"], group["acc_y"], group["acc_z"], label=c)
ax.set_xlabel("X-axis")
ax.set_ylabel("Y-axis")
ax.set_zlabel("Z-axis")
plt.legend()
if INTERACTIVE:
    plt.show()
plt.savefig(part5_figures / "Clustering - KMeans.png")

fig = plt.figure(figsize=(15, 15))
ax = fig.add_subplot(projection="3d")
for c, group in df_cluster.groupby("label"):
    ax.scatter(group["acc_x"], group["acc_y"], group["acc_z"], label=c)
ax.set_xlabel("X-axis")
ax.set_ylabel("Y-axis")
ax.set_zlabel("Z-axis")
plt.legend()
if INTERACTIVE:
    plt.show()
plt.savefig(part5_figures / "Clustering - real.png")


# --------------------------------------------------------------
# Export dataset
# --------------------------------------------------------------

df_cluster.to_pickle(interim_path / "03_data_features.pkl")
