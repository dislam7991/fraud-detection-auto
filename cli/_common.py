import argparse
import sys

import yaml

from autoinsurance.validation import ValidationError


def run_stage(stage_fn):
    """Read params.yaml and run one pipeline stage.

    When a validation check fails, print the message and exit with code 1.
    DVC and CI stop on a non-zero exit code.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", required=True)
    with open(ap.parse_args().params) as f:
        p = yaml.safe_load(f)
    try:
        stage_fn(p)
    except ValidationError as e:
        sys.exit(f"ERROR: {e}")
