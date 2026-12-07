from autoinsurance.pipeline.evaluate import drift_report
from cli._common import run_stage

if __name__ == "__main__":
    run_stage(drift_report)
