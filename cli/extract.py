from autoinsurance.etl.extract import run_extract
from cli._common import run_stage

if __name__ == "__main__":
    run_stage(run_extract)
