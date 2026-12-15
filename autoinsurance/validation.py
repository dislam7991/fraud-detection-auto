"""Data validation checks that stop the pipeline.

Each data stage (extract, transform, split) calls one function from this module
before it writes its output file. A function collects every failed check and then
raises one ValidationError. The message names the stage, the check, and the numbers.
"""
import pandas as pd
import yaml
from pandas.api.types import is_bool_dtype, is_numeric_dtype

TARGET_MAP = {"Y": 1, "N": 0}


class ValidationError(Exception):
    """The data failed one or more validation checks."""


def load_schema(path) -> dict:
    """Read the expected columns from a YAML file. Return {column name: rule}."""
    with open(path) as f:
        return yaml.safe_load(f)["columns"]


# --- single checks. Each check returns a list of failure messages. An empty list is a pass. ---

def check_columns(df: pd.DataFrame, schema: dict) -> list:
    """The table must have each schema column, and no other column."""
    failures = []
    missing = [c for c in schema if c not in df.columns]
    extra = [c for c in df.columns if c not in schema]
    if missing:
        failures.append(f"[schema] {len(missing)} expected column(s) are missing: {missing}")
    if extra:
        failures.append(f"[schema] {len(extra)} column(s) are not in the schema: {extra}")
    return failures


def check_types(df: pd.DataFrame, schema: dict) -> list:
    """Each column must have the type and the value range that the schema gives."""
    failures = []
    for col, rule in schema.items():
        if col not in df.columns:
            continue  # check_columns reports this
        s = df[col]
        if not (is_numeric_dtype(s) or is_bool_dtype(s)):
            failures.append(f"[schema] column '{col}' must be numeric, but its type is {s.dtype}")
            continue
        values = s.dropna()
        if rule["type"] == "binary":
            bad = sorted(set(values.unique().tolist()) - {0, 1})
            if bad:
                failures.append(f"[schema] column '{col}' must contain only 0 and 1, but it contains {bad[:5]}")
        if rule.get("min") is not None and len(values) and values.min() < rule["min"]:
            failures.append(f"[schema] column '{col}' has the value {values.min()}, which is below the minimum {rule['min']}")
        if rule.get("max") is not None and len(values) and values.max() > rule["max"]:
            failures.append(f"[schema] column '{col}' has the value {values.max()}, which is above the maximum {rule['max']}")
    return failures


def check_min_rows(df: pd.DataFrame, min_rows: int) -> list:
    if len(df) < min_rows:
        return [f"[row count] the table has {len(df)} rows, and the minimum is {min_rows}"]
    return []


def check_same_rows(n_rows: int, expected: int, expected_from: str) -> list:
    if n_rows != expected:
        return [f"[row count] the output has {n_rows} rows, but {expected_from} has {expected} rows"]
    return []


def check_missing_rate(df: pd.DataFrame, max_rate: float) -> list:
    """The share of missing values in each column must not exceed max_rate."""
    if len(df) == 0:
        return []
    rates = df.isna().mean()
    return [
        f"[missing values] column '{col}' has {rate:.1%} missing values, and the limit is {max_rate:.1%}"
        for col, rate in rates.items()
        if rate > max_rate
    ]


def fraud_rate(df: pd.DataFrame, target: str):
    """Return the share of fraud rows, or None when the target has no usable values.

    The target can be 1/0 or Y/N. Other values and missing values do not count.
    """
    s = df[target]
    if not is_numeric_dtype(s):
        s = s.astype(str).str.strip().str.upper().map(TARGET_MAP)
    s = s[s.isin([0, 1])]
    if len(s) == 0:
        return None
    return float(s.mean())


def check_fraud_rate(df: pd.DataFrame, target: str, low: float, high: float) -> list:
    """The fraud rate must be between low and high."""
    if target not in df.columns:
        return [f"[fraud rate] the target column '{target}' is missing"]
    rate = fraud_rate(df, target)
    if rate is None:
        return [f"[fraud rate] the target column '{target}' has no values that are 1/0 or Y/N"]
    if not low <= rate <= high:
        return [f"[fraud rate] the fraud rate is {rate:.1%}, and the permitted range is {low:.1%} to {high:.1%}"]
    return []


# --- stage functions. Each function raises ValidationError when a check fails. ---

def _finish(stage: str, failures: list, summary: str) -> None:
    if failures:
        lines = "\n".join(f"  - {m}" for m in failures)
        raise ValidationError(
            f"Validation failed in stage '{stage}'. The stage did not write its output.\n{lines}"
        )
    print(f"[validation] stage '{stage}' passed: {summary}")


def _rules(p: dict) -> dict:
    if "validation" not in p:
        raise ValidationError("The parameters have no 'validation' section. Add it to params.yaml.")
    return p["validation"]


def validate_interim(df: pd.DataFrame, p: dict) -> None:
    """Checks for the output of the extract stage (the raw file as a table)."""
    v = _rules(p)
    schema = load_schema(v["schema"])
    failures = (
        check_columns(df, schema)
        + check_min_rows(df, v["min_rows"])
        + check_missing_rate(df, v["max_missing_rate"]["interim"])
        + check_fraud_rate(df, p["target"], v["fraud_rate"]["min"], v["fraud_rate"]["max"])
    )
    _finish("extract", failures, f"{len(df)} rows, {df.shape[1]} columns")


def validate_processed(df: pd.DataFrame, p: dict, n_rows_in: int) -> None:
    """Checks for the output of the transform stage. n_rows_in is the row count of the input."""
    v = _rules(p)
    schema = load_schema(v["schema"])
    failures = (
        check_columns(df, schema)
        + check_types(df, schema)
        + check_same_rows(len(df), n_rows_in, "the input of the stage")
        + check_min_rows(df, v["min_rows"])
        + check_missing_rate(df, v["max_missing_rate"]["processed"])
        + check_fraud_rate(df, p["target"], v["fraud_rate"]["min"], v["fraud_rate"]["max"])
    )
    _finish("transform", failures, f"{len(df)} rows, {df.shape[1]} columns")


def validate_splits(splits: dict, p: dict, full: pd.DataFrame) -> None:
    """Checks for the output of the split stage.

    splits is {"train": table, "val": table, "test": table}. full is the table before the split.
    """
    v = _rules(p)
    schema = load_schema(v["schema"])
    tgt = p["target"]
    tol = v["split_fraud_rate_tolerance"]
    overall = fraud_rate(full, tgt)

    total = sum(len(part) for part in splits.values())
    failures = check_same_rows(total, len(full), "the table before the split")
    for name, part in splits.items():
        part_failures = []
        if len(part) == 0:
            part_failures.append("[row count] the table has 0 rows")
        else:
            part_failures += check_columns(part, schema) + check_types(part, schema)
            part_failures += check_missing_rate(part, v["max_missing_rate"]["processed"])
            part_failures += check_fraud_rate(part, tgt, overall - tol, overall + tol)
        failures += [f"{name}: {m}" for m in part_failures]

    sizes = ", ".join(f"{name} {len(part)}" for name, part in splits.items())
    _finish("split", failures, f"rows: {sizes}")
