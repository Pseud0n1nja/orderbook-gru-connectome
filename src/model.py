"""Stateful recurrent model. The same module runs on full chunks for training
and on single rows (through ONNX) for inference, so train and test match."""
from __future__ import annotations

import torch
import torch.nn as nn

N_FEAT = 112


class Net(nn.Module):
    def __init__(self, hidden=128, layers=2, head=64, use_delta=True, clip=8.0):
        super().__init__()
        self.hidden, self.layers, self.use_delta, self.clip = hidden, layers, use_delta, clip
        # Per-feature preprocessing, filled from data statistics before training.
        self.register_buffer("log_mask", torch.zeros(N_FEAT))   # 1 -> signed log1p first
        self.register_buffer("mu", torch.zeros(N_FEAT))
        self.register_buffer("sd", torch.ones(N_FEAT))
        self.register_buffer("dsd", torch.ones(N_FEAT))         # scale of row-to-row deltas
        d_in = N_FEAT * (2 if use_delta else 1)
        self.gru = nn.GRU(d_in, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, head), nn.ReLU(), nn.Linear(head, 2))

    def transform(self, x):
        lx = torch.sign(x) * torch.log1p(torch.abs(x))
        return torch.where(self.log_mask.bool(), lx, x)

    def features(self, x, prev):
        """x: [B,T,112] raw; prev: [B,112] raw previous row (or first row at t=0)."""
        z = self.transform(x)
        zn = ((z - self.mu) / self.sd).clamp(-self.clip, self.clip)
        if not self.use_delta:
            return zn
        zp = self.transform(prev).unsqueeze(1)
        zprev = torch.cat([zp, z[:, :-1]], dim=1)
        dz = ((z - zprev) / self.dsd).clamp(-self.clip, self.clip)
        return torch.cat([zn, dz], dim=-1)

    def forward(self, x, h, prev):
        f = self.features(x, prev)
        out, h = self.gru(f, h)
        return self.head(out), h

    def init_state(self, batch, device):
        return torch.zeros(self.layers, batch, self.hidden, device=device)
