"""Quick look at the data: feature ranges, heavy tails, target behaviour."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FEATURE_COLUMNS, TRAIN, SeqReader  # noqa: E402

r = SeqReader(TRAIN)
print("train sequences:", r.n)
rng = np.random.default_rng(1)
idx = rng.choice(r.n, 24, replace=False)
import time
t = time.time()
data = [r.read(int(i)) for i in idx]
print(f"read {len(idx)} seqs in {time.time()-t:.1f}s")
X = np.concatenate([d[0] for d in data])
Y = np.concatenate([d[1] for d in data])

np.set_printoptions(linewidth=200, precision=3, suppress=True)
print("\nfeature  min  p1  median  p99  max  std  frac_neg  frac_zero  kurt  lag1_autocorr_of_diff")
dX = np.concatenate([np.diff(d[0], axis=0) for d in data])
for j, c in enumerate(FEATURE_COLUMNS):
    v = X[:, j]
    q = np.percentile(v, [1, 50, 99])
    k = ((v - v.mean()) ** 4).mean() / (v.var() ** 2 + 1e-12)
    print(f"{c:8s} {v.min():10.3f} {q[0]:10.3f} {q[1]:10.3f} {q[2]:10.3f} {v.max():10.3f} {v.std():9.3f} "
          f"{(v<0).mean():.2f} {(v==0).mean():.2f} {k:8.1f}")

print("\nTargets:")
for k in range(2):
    y = Y[:, k]
    print(f"t{k}: mean {y.mean():.4f} std {y.std():.4f} p1 {np.percentile(y,1):.3f} p99 {np.percentile(y,99):.3f} "
          f"|y|>2 frac {(np.abs(y)>2).mean():.4f} zero frac {(y==0).mean():.3f}")
print("corr(t0,t1):", np.corrcoef(Y[:, 0], Y[:, 1])[0, 1])
for lag in [1, 10, 100, 1000]:
    a = np.mean([np.corrcoef(d[1][:-lag, 0], d[1][lag:, 0])[0, 1] for d in data])
    b = np.mean([np.corrcoef(d[1][:-lag, 1], d[1][lag:, 1])[0, 1] for d in data])
    print(f"target autocorr lag {lag}: t0 {a:.3f} t1 {b:.3f}")
print("per-sequence target std (t0):", np.round([d[1][:, 0].std() for d in data][:12], 3))

# simple linear signal: corr of each feature (level and delta) with targets
print("\nTop |corr| level features with t0/t1:")
cs = np.array([[np.corrcoef(X[:, j], Y[:, k])[0, 1] if X[:, j].std() > 0 else 0 for k in range(2)]
               for j in range(112)])
for j in np.argsort(-np.abs(cs).max(1))[:12]:
    print(f"  {FEATURE_COLUMNS[j]:8s} {cs[j]}")
Yd = np.concatenate([d[1][1:] for d in data])
cd = np.array([[np.corrcoef(dX[:, j], Yd[:, k])[0, 1] if dX[:, j].std() > 0 else 0 for k in range(2)]
               for j in range(112)])
print("Top |corr| delta features with t0/t1:")
for j in np.argsort(-np.abs(cd).max(1))[:12]:
    print(f"  d_{FEATURE_COLUMNS[j]:8s} {cd[j]}")
# one sample row
print("\nrow 5000 of seq 0:\n", data[0][0][5000])
