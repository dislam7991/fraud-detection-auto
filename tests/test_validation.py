"""Tests for the validation checks that stop the pipeline."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from autoinsurance.etl.extract import run_extract
from autoinsurance.etl.transform import run_transform
from autoinsurance.pipeline.train import make_splits
from autoinsurance.validation import (
    ValidationError,
    check_columns,
    check_fraud_rate,
    check_min_rows,
    check_missing_rate,
    check_types,
    fraud_rate,
    validate_interim,
    validate_processed,
    validate_splits,
)
from tests.helpers import REPO_ROOT, validation_rules

SCHEMA = {
    "vehicle_claim": {"type": "number", "min": 0},
    "incident_state_VA": {"type": "binary"},
    "fraud_reported": {"type": "binary"},
}
N_ROWS = 1000


def good_table(n=N_ROWS, fraud_share=0.25):
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "vehicle_claim": rng.integers(100, 50000, n),
            "incident_state_VA": rng.integers(0, 2, n),
            "fraud_reported": (np.arange(n) < n * fraud_share).astype(int),
        }
    )


@pytest.fixture
def params(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return {
        "paths": {
            "raw": str(tmp_path / "raw.csv"),
            "interim": str(tmp_path / "interim.parquet"),
            "processed": str(tmp_path / "processed.parquet"),
            "train": str(tmp_path / "train.parquet"),
            "val": str(tmp_path / "val.parquet"),
            "test": str(tmp_path / "test.parquet"),
        },
        "target": "fraud_reported",
        "split": {"test_size": 0.2, "val_size": 0.125, "random_state": 42},
        "validation": validation_rules(
            tmp_path,
            SCHEMA,
            min_rows=800,
            max_missing_rate={"interim": 0.05, "processed": 0.0},
            fraud_rate={"min": 0.15, "max": 0.35},
        ),
    }


# --- single checks ---

def test_good_table_passes_each_check():
    df = good_table()
    assert check_columns(df, SCHEMA) == []
    assert check_types(df, SCHEMA) == []
    assert check_min_rows(df, 800) == []
    assert check_missing_rate(df, 0.0) == []
    assert check_fraud_rate(df, "fraud_reported", 0.15, 0.35) == []


def test_schema_check_names_a_missing_column():
    failures = check_columns(good_table().drop(columns=["incident_state_VA"]), SCHEMA)
    assert len(failures) == 1
    assert "missing" in failures[0] and "incident_state_VA" in failures[0]


def test_schema_check_names_an_unexpected_column():
    failures = check_columns(good_table().assign(policy_number=1), SCHEMA)
    assert len(failures) == 1
    assert "not in the schema" in failures[0] and "policy_number" in failures[0]


def test_type_check_rejects_text_in_a_numeric_column():
    df = good_table().astype({"vehicle_claim": str})
    failures = check_types(df, SCHEMA)
    assert len(failures) == 1
    assert "vehicle_claim" in failures[0] and "must be numeric" in failures[0]


def test_type_check_rejects_a_value_other_than_0_or_1_in_a_binary_column():
    df = good_table()
    df.loc[0, "incident_state_VA"] = 2
    failures = check_types(df, SCHEMA)
    assert len(failures) == 1
    assert "incident_state_VA" in failures[0] and "[2]" in failures[0]


def test_type_check_rejects_a_value_below_the_minimum():
    df = good_table()
    df.loc[0, "vehicle_claim"] = -50
    failures = check_types(df, SCHEMA)
    assert len(failures) == 1
    assert "-50" in failures[0] and "minimum" in failures[0]


def test_row_count_check_gives_both_numbers():
    failures = check_min_rows(good_table(n=10), 800)
    assert failures == ["[row count] the table has 10 rows, and the minimum is 800"]


def test_missing_rate_check_names_only_the_column_above_the_limit():
    df = good_table(n=100).astype({"vehicle_claim": float, "incident_state_VA": float})
    df.loc[:9, "vehicle_claim"] = np.nan      # 10 % missing: above the 5 % limit
    df.loc[:1, "incident_state_VA"] = np.nan  # 2 % missing: below the limit
    failures = check_missing_rate(df, 0.05)
    assert len(failures) == 1
    assert "vehicle_claim" in failures[0] and "10.0%" in failures[0]


def test_missing_rate_at_the_limit_passes():
    df = good_table(n=100).astype({"vehicle_claim": float})
    df.loc[:4, "vehicle_claim"] = np.nan  # exactly 5 %
    assert check_missing_rate(df, 0.05) == []


@pytest.mark.parametrize("share", [0.02, 0.60])
def test_fraud_rate_outside_the_range_fails(share):
    failures = check_fraud_rate(good_table(fraud_share=share), "fraud_reported", 0.15, 0.35)
    assert len(failures) == 1
    assert f"{share:.1%}" in failures[0]


def test_fraud_rate_reads_a_text_target():
    df = pd.DataFrame({"fraud_reported": ["Y", "N", "n", "N"]})
    assert fraud_rate(df, "fraud_reported") == 0.25


def test_fraud_rate_check_fails_when_the_target_is_missing():
    failures = check_fraud_rate(good_table().drop(columns=["fraud_reported"]), "fraud_reported", 0.15, 0.35)
    assert len(failures) == 1 and "missing" in failures[0]


# --- stage functions ---

def test_stage_functions_pass_a_good_table(params):
    df = good_table()
    validate_interim(df, params)
    validate_processed(df, params, n_rows_in=len(df))


def test_one_error_lists_each_failed_check(params):
    df = good_table(n=10, fraud_share=1.0).drop(columns=["incident_state_VA"])
    with pytest.raises(ValidationError) as err:
        validate_interim(df, params)
    message = str(err.value)
    assert "stage 'extract'" in message
    assert "[schema]" in message and "[row count]" in message and "[fraud rate]" in message


def test_processed_check_fails_when_the_transform_loses_rows(params):
    df = good_table()
    with pytest.raises(ValidationError, match=r"the output has 1000 rows, but the input of the stage has 1200 rows"):
        validate_processed(df, params, n_rows_in=1200)


def test_processed_check_permits_no_missing_values(params):
    df = good_table().astype({"vehicle_claim": float})
    df.loc[0, "vehicle_claim"] = np.nan
    validate_interim(df, params)  # 0.1 % missing is below the 5 % limit for the extract stage
    with pytest.raises(ValidationError, match="missing values"):
        validate_processed(df, params, n_rows_in=len(df))


def test_missing_validation_section_stops_the_stage(params):
    del params["validation"]
    with pytest.raises(ValidationError, match="no 'validation' section"):
        validate_interim(good_table(), params)


def test_split_check_fails_when_rows_are_lost(params):
    df = good_table()
    splits = {"train": df.iloc[:700], "val": df.iloc[700:800], "test": df.iloc[800:990]}
    with pytest.raises(ValidationError, match=r"the output has 990 rows, but the table before the split has 1000"):
        validate_splits(splits, params, df)


def test_split_check_fails_when_a_split_has_a_different_fraud_rate(params):
    # The fraud rows are the first 250 rows. A split by position puts all of them in train.
    df = good_table()
    splits = {"train": df.iloc[:700], "val": df.iloc[700:800], "test": df.iloc[800:]}
    with pytest.raises(ValidationError) as err:
        validate_splits(splits, params, df)
    message = str(err.value)
    assert "train: [fraud rate]" in message and "test: [fraud rate]" in message


def test_split_check_fails_when_a_split_is_empty(params):
    df = good_table()
    splits = {"train": df.iloc[:1000], "val": df.iloc[:0], "test": df.iloc[:0]}
    with pytest.raises(ValidationError, match=r"val: \[row count\] the table has 0 rows"):
        validate_splits(splits, params, df)


# --- a failed check must stop the stage before the stage writes its output ---

def test_extract_writes_no_file_when_validation_fails(params):
    good_table(n=10).to_csv(params["paths"]["raw"], index=False)
    with pytest.raises(ValidationError):
        run_extract(params)
    assert not Path(params["paths"]["interim"]).exists()


def test_transform_writes_no_file_when_validation_fails(params):
    good_table().assign(policy_number=1).to_parquet(params["paths"]["interim"], index=False)
    with pytest.raises(ValidationError, match="policy_number"):
        run_transform(params)
    assert not Path(params["paths"]["processed"]).exists()


def test_split_writes_no_file_when_validation_fails(params):
    good_table().assign(policy_number=1).to_parquet(params["paths"]["processed"], index=False)
    with pytest.raises(ValidationError, match="policy_number"):
        make_splits(params)
    for name in ("train", "val", "test"):
        assert not Path(params["paths"][name]).exists()


def test_good_data_goes_through_the_three_data_stages(params):
    good_table().to_csv(params["paths"]["raw"], index=False)
    run_extract(params)
    run_transform(params)
    make_splits(params)
    sizes = [len(pd.read_parquet(params["paths"][name])) for name in ("train", "val", "test")]
    assert sizes == [700, 100, 200]


# --- the command-line script and the real configuration ---

def test_command_exits_with_code_1_and_a_clear_message(params, tmp_path):
    good_table(n=10).to_csv(params["paths"]["raw"], index=False)
    params_file = tmp_path / "params.yaml"
    params_file.write_text(yaml.safe_dump(params))

    result = subprocess.run(
        [sys.executable, "-m", "cli.extract", "--params", str(params_file)],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )

    assert result.returncode == 1
    assert "ERROR: Validation failed in stage 'extract'" in result.stderr
    assert "the table has 10 rows, and the minimum is 800" in result.stderr
    assert "Traceback" not in result.stderr


def test_data_file_in_the_repository_passes_the_rules_in_params_yaml(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    p = yaml.safe_load((REPO_ROOT / "params.yaml").read_text())
    df = pd.read_csv(p["paths"]["raw"])
    validate_interim(df, p)
    validate_processed(df, p, n_rows_in=len(df))
