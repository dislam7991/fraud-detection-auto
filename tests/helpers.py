from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def validation_rules(tmp_path, columns, **overrides):
    """Write a schema file to tmp_path and return a 'validation' section for the parameters.

    columns is {column name: rule}, for example {"fraud_reported": {"type": "binary"}}.
    The default limits are wide, so that a small test table passes. A test narrows one limit
    with a keyword argument, for example min_rows=800.
    """
    schema_path = Path(tmp_path) / "schema.yaml"
    schema_path.write_text(yaml.safe_dump({"columns": columns}))
    rules = {
        "schema": str(schema_path),
        "min_rows": 1,
        "max_missing_rate": {"interim": 1.0, "processed": 0.0},
        "fraud_rate": {"min": 0.0, "max": 1.0},
        "split_fraud_rate_tolerance": 0.02,
    }
    rules.update(overrides)
    return rules
