from pathlib import Path
import pandas as pd

from autoinsurance.validation import validate_interim


def run_extract(p):
    raw = Path(p["paths"]["raw"])
    df = pd.read_csv(raw)
    validate_interim(df, p)  # raises ValidationError before the stage writes its output
    Path(p["paths"]["interim"]).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p["paths"]["interim"], index=False)
