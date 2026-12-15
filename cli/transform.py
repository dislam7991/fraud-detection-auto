from autoinsurance.etl.transform import run_transform
from cli._common import run_stage

if __name__ == "__main__":
    run_stage(run_transform)
