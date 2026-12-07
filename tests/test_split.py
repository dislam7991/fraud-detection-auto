import numpy as np
import pandas as pd
import pytest

from autoinsurance.pipeline.train import make_splits
from tests.helpers import validation_rules

N_ROWS = 1000
FRAUD_RATE = 0.25


@pytest.fixture
def params(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "claim_id": np.arange(N_ROWS),
            "vehicle_claim": rng.integers(100, 50000, N_ROWS),
            "fraud_reported": (np.arange(N_ROWS) < N_ROWS * FRAUD_RATE).astype(int),
        }
    )
    processed = tmp_path / "dataset.parquet"
    df.to_parquet(processed, index=False)
    return {
        "paths": {
            "processed": str(processed),
            "train": str(tmp_path / "train.parquet"),
            "val": str(tmp_path / "val.parquet"),
            "test": str(tmp_path / "test.parquet"),
        },
        "target": "fraud_reported",
        "split": {"test_size": 0.2, "val_size": 0.125, "random_state": 42},
        "validation": validation_rules(
            tmp_path,
            {
                "claim_id": {"type": "number"},
                "vehicle_claim": {"type": "number"},
                "fraud_reported": {"type": "binary"},
            },
        ),
    }


def _read(params):
    return [pd.read_parquet(params["paths"][name]) for name in ("train", "val", "test")]


def test_split_sizes_are_70_10_20_percent(params):
    make_splits(params)
    train, val, test = _read(params)
    assert (len(train), len(val), len(test)) == (700, 100, 200)


def test_each_row_is_in_exactly_one_split(params):
    make_splits(params)
    ids = pd.concat(_read(params))["claim_id"]
    assert len(ids) == N_ROWS
    assert ids.is_unique


def test_each_split_keeps_the_fraud_rate(params):
    make_splits(params)
    for part in _read(params):
        assert part["fraud_reported"].mean() == pytest.approx(FRAUD_RATE, abs=0.01)


def test_same_random_state_gives_the_same_split(params):
    make_splits(params)
    first = _read(params)
    make_splits(params)
    second = _read(params)
    for a, b in zip(first, second):
        pd.testing.assert_frame_equal(a, b)


def test_different_random_state_gives_a_different_split(params):
    make_splits(params)
    first_test_ids = set(_read(params)[2]["claim_id"])
    params["split"]["random_state"] = 7
    make_splits(params)
    second_test_ids = set(_read(params)[2]["claim_id"])
    assert first_test_ids != second_test_ids
