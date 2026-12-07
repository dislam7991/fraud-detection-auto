from pathlib import Path
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from autoinsurance.validation import validate_processed

TARGET_MAP = {"Y": 1, "N": 0}


def _text_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if not is_numeric_dtype(df[c]) and not is_bool_dtype(df[c])]


def _basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    text_cols = _text_columns(df)
    # normalise text, and keep missing values as missing
    for c in text_cols:
        cleaned = df[c].astype(str).str.lower().str.replace(" ", "_")
        df[c] = cleaned.where(df[c].notna(), None)
    # impute missing values
    for c in df.columns:
        if c in text_cols:
            mode = df[c].mode()
            if not mode.empty:
                df[c] = df[c].fillna(mode.iloc[0])
        elif not is_bool_dtype(df[c]):
            df[c] = df[c].fillna(df[c].median())
    return df


def _encode_target(s: pd.Series) -> pd.Series:
    """Map a Y/N target to 1/0. Stop if the column has a value that is not Y or N."""
    if is_numeric_dtype(s):
        return s
    mapped = s.astype(str).str.strip().str.upper().map(TARGET_MAP)
    unknown = sorted(s[mapped.isna()].astype(str).unique())
    if unknown:
        raise ValueError(f"Target column '{s.name}' has values that are not Y or N: {unknown}")
    return mapped.astype(int)


def run_transform(p):
    df = pd.read_parquet(p["paths"]["interim"])
    n_rows_in = len(df)
    tgt = p["target"]
    if tgt in df.columns:
        # encode the target first, so that the text cleaning does not change it
        df[tgt] = _encode_target(df[tgt])
    df = _basic_clean(df)
    validate_processed(df, p, n_rows_in)  # raises ValidationError before the stage writes its output
    Path(p["paths"]["processed"]).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p["paths"]["processed"], index=False)
