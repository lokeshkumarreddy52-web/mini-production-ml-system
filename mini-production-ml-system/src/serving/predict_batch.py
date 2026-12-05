"""Batch scoring CLI.

python -m src.serving.predict_batch --input data/unseen_batch_sample.csv \
       --output outputs/predictions.csv
"""
import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

from src.config import ARTIFACT_DIR, ID_COL, RAW_FEATURES
from src.inference import ChurnPredictor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("predict_batch")


def run(input_path, output_path, artifact_dir=ARTIFACT_DIR, chunk_size=50_000) -> dict:
    predictor = ChurnPredictor(Path(artifact_dir))
    log.info("model_loaded=%s version=%s", predictor.loaded, predictor.version)
    t0, n, fallback, parts = time.perf_counter(), 0, 0, []
    first = True
    for chunk in pd.read_csv(input_path, chunksize=chunk_size):
        if first:
            present = [c for c in RAW_FEATURES if c in chunk.columns]
            if len(present) < len(RAW_FEATURES) // 2:
                raise SystemExit(f"Input has only {len(present)}/{len(RAW_FEATURES)} expected "
                                 "feature columns - wrong file?")
            if ID_COL not in chunk.columns:
                log.warning("'%s' column missing; using row index as record id", ID_COL)
            missing = sorted(set(RAW_FEATURES) - set(chunk.columns))
            if missing:
                log.warning("missing columns will be imputed: %s", missing)
            first = False
        out = predictor.predict(chunk)  # vectorised over the whole chunk
        unseen = predictor.unseen_categories(chunk) if predictor.loaded else {}
        if unseen:
            log.warning("unseen categories (encoded as all-zero): %s", unseen)
        fallback += int((out["mode"] != "model").sum())
        n += len(out)
        parts.append(out)
        log.info("scored %d records so far", n)
    result = pd.concat(parts, ignore_index=True)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    secs = time.perf_counter() - t0
    summary = {"records": n, "seconds": round(secs, 3),
               "records_per_sec": round(n / secs, 1), "fallback_rows": fallback,
               "predicted_churn_rate": round(float(result["churn_prediction"].mean()), 4)}
    log.info("done: %s -> %s", summary, output_path)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="Batch churn scoring")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--artifact-dir", default=str(ARTIFACT_DIR))
    ap.add_argument("--chunk-size", type=int, default=50_000)
    a = ap.parse_args(argv)
    if not Path(a.input).exists():
        log.error("input file not found: %s", a.input); sys.exit(1)
    run(a.input, a.output, a.artifact_dir, a.chunk_size)


if __name__ == "__main__":
    main()
