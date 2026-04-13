"""
data_prep.py — Data loading, cleaning, and feature engineering.

Public API:
    load_raw()              → raw DataFrame
    add_total_lift(df)      → df with total_lift column (fillna-safe, for v1)
    clean_data(df)          → cleaned v2 DataFrame (outliers removed, survey cleaned)
    prepare_features(df)    → X, y, feature_cols
    save_processed(df, ver) → write to data/processed/{ver}/data.csv
    load_processed(ver)     → read from data/processed/{ver}/data.csv
"""
import numpy as np
import pandas as pd

from src.config import RAW_DATA, VERSION_PATHS


# ── Loading ───────────────────────────────────────────────────────────────────

def load_raw(path=None):
    """Load raw athletes.csv (or any CSV at path)."""
    return pd.read_csv(path or RAW_DATA)


def load_processed(version: str) -> pd.DataFrame:
    """Load data/processed/{version}/data.csv."""
    path = VERSION_PATHS.get(version)
    if path is None:
        raise ValueError(f"Unknown version '{version}'. Use 'v1' or 'v2'.")
    if not path.exists():
        raise FileNotFoundError(
            f"Processed data not found: {path}\n"
            "Run first:  python main.py --prepare"
        )
    return pd.read_csv(path)


def save_processed(df: pd.DataFrame, version: str) -> None:
    """Save DataFrame to data/processed/{version}/data.csv."""
    path = VERSION_PATHS[version]
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"  Saved {version}: {path}  ({len(df):,} rows x {df.shape[1]} cols)")


# ── Transformations ───────────────────────────────────────────────────────────

def add_total_lift(df: pd.DataFrame) -> pd.DataFrame:
    """Add total_lift = sum of 4 lift columns. Uses fillna(0) — safe for raw v1."""
    df = df.copy()
    df["total_lift"] = df[["deadlift", "candj", "snatch", "backsq"]].fillna(0).sum(axis=1)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply the full v2 cleaning pipeline:
      1. Drop rows missing critical columns
      2. Remove irrelevant columns
      3. Remove outliers (weight, gender, age, height, lifts)
      4. Clean survey 'Decline to answer' responses
      5. Add total_lift (exact sum — all lifts are non-null after cleaning)
    """
    data = df.copy()

    # 1. Drop rows missing critical columns
    data = data.dropna(subset=[
        "region", "age", "weight", "height", "howlong", "gender", "eat",
        "train", "background", "experience", "schedule",
        "deadlift", "candj", "snatch", "backsq",
    ])

    # 2. Remove irrelevant columns
    data = data.drop(columns=[
        "affiliate", "team", "name", "athlete_id",
        "fran", "helen", "grace", "filthy50", "fgonebad",
        "run400", "run5k", "pullups", "train",
    ])

    # 3. Remove outliers
    data = data[data["weight"] < 1500]
    data = data[data["gender"] != "--"]
    data = data[data["age"] >= 18]
    data = data[(data["height"] > 48) & (data["height"] < 96)]

    # Deadlift — gender-specific world-record limits
    # (fixes typo in PDF where 'v2["deadlift"]' should be 'data["deadlift"]')
    data = data[(data["deadlift"] > 0) & (
        ((data["gender"] != "Female") & (data["deadlift"] <= 1105)) |
        ((data["gender"] == "Female") & (data["deadlift"] <= 636))
    )]
    data = data[(data["candj"]  > 0) & (data["candj"]  <= 395)]
    data = data[(data["snatch"] > 0) & (data["snatch"] <= 496)]
    data = data[(data["backsq"] > 0) & (data["backsq"] <= 1069)]

    # 4. Clean survey 'Decline to answer'
    data = data.replace({"Decline to answer|": np.nan})
    data = data.dropna(subset=["background", "experience", "schedule", "howlong", "eat"])

    # 5. Add total_lift (exact sum — no nulls remain)
    data["total_lift"] = data["deadlift"] + data["candj"] + data["snatch"] + data["backsq"]

    return data.reset_index(drop=True)


# ── Feature Engineering ───────────────────────────────────────────────────────

def _encode_survey_col(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Convert a pipe-delimited multi-label column to binary indicator columns."""
    if col not in df.columns:
        return pd.DataFrame(index=df.index)
    dummies = df[col].fillna("").str.strip("|").str.get_dummies(sep="|")
    drop_cols = [c for c in dummies.columns if "Decline" in c or not c.strip()]
    dummies = dummies.drop(columns=drop_cols, errors="ignore")
    dummies.columns = [
        f"{col}__{c.strip().lower().replace(' ', '_').replace('/', '_')[:25]}"
        for c in dummies.columns
    ]
    return dummies


def prepare_features(df: pd.DataFrame, fit_cols: list = None):
    """
    Build feature matrix X and target vector y.

    Features used (do NOT include individual lift columns — that would be trivial):
      - Numeric:  age, weight, height
      - One-hot:  gender, region (top-10 frequencies + 'Other')
      - Binary:   eat, howlong, background, experience, schedule (pipe-split)

    Target: total_lift  (rows with total_lift <= 0 are dropped)

    Args:
        df:        DataFrame containing total_lift column
        fit_cols:  If provided, reindex X to this exact column list.
                   Use to enforce v1/v2 schema consistency when comparing models.

    Returns:
        X          (pd.DataFrame, float32)
        y          (np.ndarray,   float32)
        feature_cols (list[str])
    """
    df = df.copy()
    df = df[df["total_lift"] > 0].reset_index(drop=True)
    y  = df["total_lift"].values.astype(np.float32)

    # Numeric
    num_cols = [c for c in ["age", "weight", "height"] if c in df.columns]
    X_num = df[num_cols].fillna(df[num_cols].median())

    # Gender one-hot
    X_gender = pd.get_dummies(
        df["gender"].fillna("Unknown").astype(str), prefix="gender"
    ).astype(float)

    # Region one-hot (top-10 + 'Other')
    if "region" in df.columns:
        top_regions = df["region"].value_counts().nlargest(10).index
        region_col  = df["region"].where(df["region"].isin(top_regions), other="Other")
        X_region = pd.get_dummies(region_col.fillna("Other"), prefix="region").astype(float)
    else:
        X_region = pd.DataFrame(index=df.index)

    # Survey multi-label columns
    survey_parts = [
        _encode_survey_col(df, c)
        for c in ["eat", "howlong", "background", "experience", "schedule"]
    ]

    X = pd.concat([X_num, X_gender, X_region] + survey_parts, axis=1).astype(float)

    if fit_cols is not None:
        X = X.reindex(columns=fit_cols, fill_value=0.0)

    return X, y, list(X.columns)
