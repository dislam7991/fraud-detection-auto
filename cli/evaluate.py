from autoinsurance.pipeline.evaluate import evaluate_and_report
from cli._common import run_stage

if __name__ == "__main__":
    run_stage(evaluate_and_report)
