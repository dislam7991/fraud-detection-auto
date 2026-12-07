import os
import tempfile

# The pipeline modules call mlflow.set_experiment() at import time.
# Point MLflow at a temporary folder so that the tests do not write to ./mlruns.
os.environ["MLFLOW_TRACKING_URI"] = "file:" + tempfile.mkdtemp(prefix="mlruns-test-")
