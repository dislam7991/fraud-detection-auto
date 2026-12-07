import numpy as np
import pandas as pd
import pytest

from autoinsurance.etl.transform import _basic_clean, run_transform
from tests.helpers import REPO_ROOT, validation_rules


def test_text_columns_become_lower_case_with_underscores():
    df = pd.DataFrame({"collision_type": ["Rear Collision", "SIDE Collision"]})
    out = _basic_clean(df)
    assert out["collision_type"].tolist() == ["rear_collision", "side_collision"]


def test_missing_numbers_get_the_column_median():
    df = pd.DataFrame({"vehicle_claim": [100.0, np.nan, 300.0, 1000.0]})
    out = _basic_clean(df)
    assert out["vehicle_claim"].tolist() == [100.0, 300.0, 300.0, 1000.0]


def test_missing_text_gets_the_most_frequent_value():
    df = pd.DataFrame({"auto_make": ["Honda", None, "Honda", "Audi"]})
    out = _basic_clean(df)
    assert out["auto_make"].tolist() == ["honda", "honda", "honda", "audi"]


def test_clean_does_not_change_the_input_table():
    df = pd.DataFrame({"auto_make": ["Honda", None], "vehicle_claim": [1.0, np.nan]})
    before = df.copy()
    _basic_clean(df)
    pd.testing.assert_frame_equal(df, before)


def _params(tmp_path):
    return {
        "paths": {
            "interim": str(tmp_path / "interim.parquet"),
            "processed": str(tmp_path / "processed.parquet"),
        },
        "target": "fraud_reported",
        "validation": validation_rules(
            tmp_path, {"vehicle_claim": {"type": "number"}, "fraud_reported": {"type": "binary"}}
        ),
    }


def test_transform_maps_a_text_target_to_1_and_0(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = _params(tmp_path)
    pd.DataFrame(
        {"vehicle_claim": [1, 2, 3, 4], "fraud_reported": ["Y", "N", "y", "N"]}
    ).to_parquet(p["paths"]["interim"], index=False)

    run_transform(p)

    out = pd.read_parquet(p["paths"]["processed"])
    assert out["fraud_reported"].tolist() == [1, 0, 1, 0]


def test_transform_stops_on_an_unknown_target_value(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = _params(tmp_path)
    pd.DataFrame(
        {"vehicle_claim": [1, 2], "fraud_reported": ["Y", "maybe"]}
    ).to_parquet(p["paths"]["interim"], index=False)

    with pytest.raises(ValueError, match="maybe"):
        run_transform(p)


def test_transform_keeps_the_prepared_data_file_unchanged(tmp_path, monkeypatch):
    """The data file in this repository is numeric and complete. The transform must not change it."""
    raw = pd.read_csv("data/raw/insurance_claimsV4.csv")
    monkeypatch.chdir(tmp_path)
    p = _params(tmp_path)
    p["validation"]["schema"] = str(REPO_ROOT / "schema.yaml")  # the schema of the real data file
    raw.to_parquet(p["paths"]["interim"], index=False)

    run_transform(p)

    out = pd.read_parquet(p["paths"]["processed"])
    pd.testing.assert_frame_equal(out, raw)
