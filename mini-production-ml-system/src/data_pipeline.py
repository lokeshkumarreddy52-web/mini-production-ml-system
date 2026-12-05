"""Ingestion, cleaning, leak-free splitting and preprocessing pipeline.

Leakage rule: every fitted transformer (imputer, scaler, encoder) is fitted on
the TRAIN partition only and merely applied to validation/test/inference data.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (ADDON_COLS, CATEGORICAL, DATA_PATH, ID_COL, NUMERIC,
                        SEED, TARGET)


def load_raw(path=DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Stateless cleaning (safe to apply before the split: nothing is learned)."""
    df = df.copy()
    # 11 rows have blank TotalCharges (tenure == 0): coerce to NaN, impute later
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    if TARGET in df.columns and not pd.api.types.is_numeric_dtype(df[TARGET]):
        df[TARGET] = (df[TARGET].str.strip().str.lower() == "yes").astype(int)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Stateless feature engineering, identical for train and inference."""
    df = df.copy()
    for c in ADDON_COLS:  # tolerate absent columns at inference time
        if c not in df.columns:
            df[c] = np.nan
    df["n_addons"] = (df[ADDON_COLS] == "Yes").sum(axis=1).astype(float)
    return df


def coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    """Make dtypes uniform so imputers/encoders behave identically everywhere."""
    df = df.copy()
    for c in NUMERIC:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    for c in CATEGORICAL:
        if c not in df.columns:
            df[c] = np.nan
        df[c] = df[c].astype(object).where(df[c].notna(), np.nan)
    return df


def prepare_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Full stateless path used by training AND serving."""
    return coerce_types(add_features(clean(df)))


def stratified_split(df: pd.DataFrame, seed: int = SEED):
    """60/20/20 stratified split.

    The Telco dataset is cross-sectional (no event timestamps), so a temporal
    cut-off is impossible; stratification preserves the ~26.5% churn rate in
    every partition, which keeps PR-AUC estimates comparable.
    """
    train_val, test = train_test_split(
        df, test_size=0.20, stratify=df[TARGET], random_state=seed)
    train, val = train_test_split(
        train_val, test_size=0.25, stratify=train_val[TARGET], random_state=seed)
    return (train.reset_index(drop=True), val.reset_index(drop=True),
            test.reset_index(drop=True))


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        # unseen categories at inference -> all-zero one-hot row, no crash
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([("num", numeric, NUMERIC),
                              ("cat", categorical, CATEGORICAL)])


def load_splits():
    df = prepare_frame(load_raw())
    assert df[ID_COL].is_unique, "duplicate customer IDs"
    return stratified_split(df)
