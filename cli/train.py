from autoinsurance.pipeline.train import train_and_log
from cli._common import run_stage

if __name__ == "__main__":
    run_stage(train_and_log)
