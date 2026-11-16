"""Score a packaged submission folder row-by-row, exactly like the platform,
on the first N validation sequences (official GlobalAccumulator).

  .venv/bin/python src/score_submission.py submission --n 50
"""
import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "wnn_connectome_starterpack"))
from utils import (DataPoint, FEATURE_COLUMNS, GlobalAccumulator, SEQUENCE_LENGTH,  # noqa: E402
                   TARGET_COLUMNS, validate_sequence)
import pyarrow.parquet as pq  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("--n", type=int, default=50)
ap.add_argument("--data", default=str(ROOT / "wnn_connectome_starterpack/datasets/valid.parquet"))
a = ap.parse_args()

spec = importlib.util.spec_from_file_location("solution", Path(a.folder) / "solution.py")
mod = importlib.util.module_from_spec(spec)
sys.path.insert(0, str(Path(a.folder).resolve()))
spec.loader.exec_module(mod)
model = mod.PredictionModel()

pf = pq.ParquetFile(a.data)
acc = GlobalAccumulator()
t_model = 0.0
for g in range(min(a.n, pf.num_row_groups)):
    t = pf.read_row_group(g, use_threads=False)
    seq, need = validate_sequence(t)
    X = np.column_stack([t[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
    Y = np.column_stack([t[c].to_numpy() for c in TARGET_COLUMNS]).astype(np.float32)
    P = np.full((SEQUENCE_LENGTH, 2), np.nan, np.float32)
    t0 = time.perf_counter()
    for s in range(SEQUENCE_LENGTH):
        v = model.predict(DataPoint(seq, s, bool(need[s]), X[s]))
        if need[s]:
            P[s] = v
        else:
            assert v is None
    t_model += time.perf_counter() - t0
    acc.add(Y, P, t["is_scored"].to_numpy().astype(bool) & need)
r = acc.result()
us = t_model / ((g + 1) * SEQUENCE_LENGTH) * 1e6
print(f"seqs={g+1} wp={r['weighted_pearson']:.5f} t0={r['t0']:.5f} t1={r['t1']:.5f} "
      f"{us:.1f} us/row -> full test (39.4M rows) ~{us*39.4e6/1e6/60:.1f} min on this machine")
