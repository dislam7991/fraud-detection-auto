from autoinsurance.pipeline.train import make_splits
from cli._common import run_stage

if __name__ == "__main__":
    run_stage(make_splits)
