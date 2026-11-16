"""Stateful ONNX GRU submission (copied into submission/ by src/export.py).

Each row costs one session.run. State carried between rows: the GRU hidden
vectors and the previous row's transformed features (for delta inputs).
"""
from pathlib import Path
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent


class PredictionModel:
    def __init__(self):
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 1
        opt.inter_op_num_threads = 1
        opt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opt.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opt.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self.sess = ort.InferenceSession(str(HERE / "model.onnx"), sess_options=opt,
                                         providers=["CPUExecutionProvider"])
        meta = json.loads((HERE / "model_meta.json").read_text())
        self.h_names = meta["hidden_inputs"]
        self.zeros = {n: np.zeros((1, 1, H), dtype=np.float32)
                      for n, H in zip(self.h_names, meta["hidden_sizes"])}
        self.feed = None
        self.seq_ix = None

    def predict(self, data_point):
        x = np.asarray(data_point.state, dtype=np.float32).reshape(1, 1, 112)
        if data_point.seq_ix != self.seq_ix:
            # New sequence: zero the hidden state; previous row := this row (delta 0).
            self.seq_ix = data_point.seq_ix
            feed = {"features": x, "zprev": np.zeros_like(x), **self.zeros}
            feed["zprev"] = self.sess.run(["next_zprev"], feed)[0]
            self.feed = feed
        feed = self.feed
        feed["features"] = x
        out = self.sess.run(None, feed)
        feed["zprev"] = out[1]
        for i, n in enumerate(self.h_names):
            feed[n] = out[2 + i]
        if not data_point.need_prediction:
            return None
        p = out[0].reshape(2)
        if not np.isfinite(p).all():
            p = np.nan_to_num(p, nan=0.0, posinf=2.0, neginf=-2.0)
        return np.clip(p, -2.0, 2.0)


if __name__ == "__main__":
    import argparse
    import sys
    sys.path.insert(0, str(HERE.parent / "wnn_connectome_starterpack"))
    from utils import ScorerStepByStep

    ap = argparse.ArgumentParser()
    ap.add_argument("--validation", required=True)
    print(ScorerStepByStep(ap.parse_args().validation).score(PredictionModel()))
