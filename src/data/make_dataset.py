import pandas as pd
from typing import List, Tuple
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

data_path = DATA_DIR / "raw" / "MetaMotion"
interim_path = DATA_DIR / "interim"

# --------------------------------------------------------------
# List all data in data/raw/MetaMotion
# --------------------------------------------------------------

files = list(data_path.glob("*.csv"))

# --------------------------------------------------------------
# Turn into function
# --------------------------------------------------------------


def read_data_from_files(files: List[Path]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    acc_df = pd.DataFrame()
    gyr_df = pd.DataFrame()

    acc_set = 1
    gyr_set = 1

    for f in files:
        parts = f.name.split("-")
        participant, label, category, *rest = parts
        category, *rest = category.split("_")
        category = category.rstrip("123")

        df = pd.read_csv(data_path / f)
        df["participant"] = participant
        df["label"] = label
        df["category"] = category

        if "Accelerometer" in f.name:
            df["set"] = acc_set
            acc_set += 1
            acc_df = pd.concat([acc_df, df])
        elif "Gyroscope" in f.name:
            df["set"] = gyr_set
            gyr_set += 1
            gyr_df = pd.concat([gyr_df, df])
        else:
            raise Exception("Unknown file type")

    acc_df = parse_timestamps(acc_df)
    gyr_df = parse_timestamps(gyr_df)

    return acc_df, gyr_df


def parse_timestamps(df: pd.DataFrame) -> pd.DataFrame:
    df.index = pd.to_datetime(df["epoch (ms)"], unit="ms")

    df = df.drop(columns=["epoch (ms)", "time (01:00)", "elapsed (s)"])

    return df


acc_df, gyr_df = read_data_from_files(files)

# --------------------------------------------------------------
# Merging datasets
# --------------------------------------------------------------

data_merged = pd.concat([acc_df.iloc[:, :3], gyr_df], axis=1)
data_merged.columns = [
    "acc_x",
    "acc_y",
    "acc_z",
    "gyr_x",
    "gyr_y",
    "gyr_z",
    "participant",
    "label",
    "category",
    "set",
]

# --------------------------------------------------------------
# Resample data (frequency conversion)
# --------------------------------------------------------------

# Accelerometer:    12.500HZ
# Gyroscope:        25.000Hz

sampling = {
    "acc_x": "mean",
    "acc_y": "mean",
    "acc_z": "mean",
    "gyr_x": "mean",
    "gyr_y": "mean",
    "gyr_z": "mean",
    "participant": "last",
    "label": "last",
    "category": "last",
    "set": "last",
}

data_merged.resample(rule="200ms").apply(sampling).dropna()

# Extract days
days = [df for d, df in data_merged.groupby(pd.Grouper(freq="D"))]

data_resampled = pd.concat(
    [df.resample(rule="200ms").apply(sampling).dropna() for df in days]
)

# --------------------------------------------------------------
# Export dataset
# --------------------------------------------------------------

data_resampled.to_pickle(interim_path / "01_data_processed.pkl")
