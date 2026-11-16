"""Shared paths, column lists, data reading and the competition metric."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "wnn_connectome_starterpack"
TRAIN = KIT / "datasets" / "train.parquet"
VALID = KIT / "datasets" / "valid.parquet"
RUNS = ROOT / "runs"

SEQ_LEN = 20_000
WARMUP = 99
N_FEAT = 112
FEATURE_COLUMNS = [f"i{i}_{g}{j}" for i in range(2)
                   for g, n in [("p", 22), ("v", 22), ("dp", 4), ("dv", 4)] for j in range(n)]
FEATURE_COLUMNS += [f"a{i}" for i in range(8)]
TARGET_COLUMNS = ["t0", "t1"]


class SeqReader:
    """Reads one whole sequence (= one parquet row group) at a time.

    The ParquetFile handle is opened lazily so the object can be sent to
    DataLoader worker processes.
    """

    def __init__(self, path: Path, with_mask: bool = False):
        self.path = Path(path)
        self.with_mask = with_mask
        self._pf = None
        self.n = pq.ParquetFile(self.path).num_row_groups

    @property
    def pf(self):
        if self._pf is None:
            self._pf = pq.ParquetFile(self.path)
        return self._pf

    def read(self, i: int):
        cols = FEATURE_COLUMNS + TARGET_COLUMNS + (["is_scored"] if self.with_mask else [])
        t = self.pf.read_row_group(i, columns=cols, use_threads=False)
        x = np.stack([t[c].to_numpy() for c in FEATURE_COLUMNS], axis=1).astype(np.float32)
        y = np.stack([t[c].to_numpy() for c in TARGET_COLUMNS], axis=1).astype(np.float32)
        m = t["is_scored"].to_numpy().astype(bool) if self.with_mask else None
        return x, y, m


class SeqDataset(torch.utils.data.Dataset):
    def __init__(self, path, indices, with_mask=False, dtype=np.float16):
        self.reader = SeqReader(path, with_mask)
        self.indices = list(indices)
        self.dtype = dtype

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, k):
        x, y, m = self.reader.read(self.indices[k])
        out = {"x": torch.from_numpy(x.astype(self.dtype)), "y": torch.from_numpy(y)}
        if m is not None:
            out["m"] = torch.from_numpy(m)
        return out


class WP:
    """Streaming Global Weighted Pearson (same maths as utils.GlobalAccumulator).

    Accumulates raw weighted sums in float64; fine for ~1e8 rows.
    """

    def __init__(self):
        self.s = np.zeros((2, 6), dtype=np.float64)  # W, Swy, Swp, Swyy, Swpp, Swyp

    def add(self, y: np.ndarray, p: np.ndarray):
        y = np.clip(y.astype(np.float64), -2, 2)
        p = np.clip(p.astype(np.float64), -2, 2)
        for k in range(2):
            w = np.abs(y[:, k])
            a, b = y[:, k], p[:, k]
            self.s[k] += [w.sum(), (w * a).sum(), (w * b).sum(), (w * a * a).sum(),
                          (w * b * b).sum(), (w * a * b).sum()]

    def result(self):
        r = []
        for k in range(2):
            W, Sy, Sp, Syy, Spp, Syp = self.s[k]
            if W < 1e-8:
                r.append(0.0)
                continue
            my, mp = Sy / W, Sp / W
            cov = Syp / W - my * mp
            vy, vp = Syy / W - my * my, Spp / W - mp * mp
            r.append(float(np.clip(cov / np.sqrt(max(vy, 1e-30) * max(vp, 1e-30)), -1, 1))
                     if vy > 1e-16 and vp > 1e-16 else 0.0)
        return {"t0": r[0], "t1": r[1], "wp": float(np.mean(r))}


def wp_loss(pred: torch.Tensor, y: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Negative batch Weighted Pearson, weights |clip(y)|, averaged over 2 targets.

    pred, y: [N, 2]; valid: [N] bool.
    """
    pred = pred[valid]
    y = y[valid].clamp(-2, 2)
    w = y.abs()
    W = w.sum(0) + 1e-8
    my = (w * y).sum(0) / W
    mp = (w * pred).sum(0) / W
    yc, pc = y - my, pred - mp
    cov = (w * yc * pc).sum(0) / W
    vy = (w * yc * yc).sum(0) / W
    vp = (w * pc * pc).sum(0) / W
    corr = cov / torch.sqrt(vy * vp + 1e-12)
    return -corr.mean()
