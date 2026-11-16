"""Fast (batched, GPU) Global WP of a checkpoint on the full validation set.

  .venv/bin/python src/evaluate.py runs/gru128_d/best.pt
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export import load  # noqa: E402
from train import evaluate  # noqa: E402

if __name__ == "__main__":
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    net = load(Path(sys.argv[1])).to(dev)
    print(evaluate(net, dev, n_seq=None, workers=4))
