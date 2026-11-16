"""Export trained checkpoints to a hand-built, minimal single-step ONNX graph
and assemble submission/.

Usage:
  .venv/bin/python src/export.py runs/h128/best.pt [runs/other/best.pt ...]

Several checkpoints become one graph (shared preprocessing, one GRU chain per
member, averaged output) so each row still costs a single session.run.
The graph is ~18 nodes for one 2-layer member; per-node overhead in ONNX
Runtime dominates at batch=1, so node count is what we minimise.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, N_FEAT  # noqa: E402
from model import Net  # noqa: E402

SUB = ROOT / "submission"
F32 = TensorProto.FLOAT


def load(ckpt: Path) -> Net:
    cfg = json.loads((ckpt.parent / "config.json").read_text())
    net = Net(cfg["hidden"], cfg["layers"], cfg["head"], use_delta=cfg.get("use_delta", True))
    net.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return net.eval()


def _reorder(w, H):
    """PyTorch GRU gate blocks (r, z, n) -> ONNX (z, r, h)."""
    return np.concatenate([w[H:2 * H], w[:H], w[2 * H:]], axis=0)


def build_graph(nets):
    ref = nets[0]
    for n in nets[1:]:
        for b in ("log_mask", "mu", "sd", "dsd"):
            assert torch.equal(getattr(n, b), getattr(ref, b)), "members must share preprocessing stats"
        assert n.use_delta == ref.use_delta
    inits, nodes = [], []

    def const(name, arr):
        inits.append(numpy_helper.from_array(np.asarray(arr, dtype=np.float32), name))
        return name

    def node(op, ins, outs, **kw):
        nodes.append(helper.make_node(op, ins, outs, **kw))
        return outs[0]

    mask = ref.log_mask.numpy().astype(bool).reshape(1, 1, -1)
    if mask.any():
        inits.append(numpy_helper.from_array(mask, "log_mask"))
        # z = where(mask, sign(x) * log1p(|x|), x)
        node("Abs", ["features"], ["ax"])
        node("Add", ["ax", const("one", [1.0])], ["ax1"])
        node("Log", ["ax1"], ["lx"])
        node("Sign", ["features"], ["sx"])
        node("Mul", ["sx", "lx"], ["slx"])
        node("Where", ["log_mask", "slx", "features"], ["z"])
    else:
        node("Identity", ["features"], ["z"])
    mu, sd, dsd = ref.mu.numpy(), ref.sd.numpy(), ref.dsd.numpy()
    if ref.use_delta:
        node("Sub", ["z", "zprev"], ["dz"])
        node("Concat", ["z", "dz"], ["f"], axis=2)
        scale = np.concatenate([1 / sd, 1 / dsd])
        shift = np.concatenate([-mu / sd, np.zeros_like(mu)])
    else:
        node("Identity", ["z"], ["f"])
        scale, shift = 1 / sd, -mu / sd
    node("Mul", ["f", const("scale", scale.reshape(1, 1, -1))], ["fs"])
    node("Add", ["fs", const("shift", shift.reshape(1, 1, -1))], ["fa"])
    node("Clip", ["fa", const("lo", -ref.clip), const("hi", ref.clip)], ["x0"])

    h_inputs, h_outputs, preds = [], [], []
    for k, net in enumerate(nets):
        H = net.hidden
        inp = "x0"
        for l in range(net.layers):
            g = net.gru
            W = _reorder(getattr(g, f"weight_ih_l{l}").detach().numpy(), H)[None]
            R = _reorder(getattr(g, f"weight_hh_l{l}").detach().numpy(), H)[None]
            B = np.concatenate([_reorder(getattr(g, f"bias_ih_l{l}").detach().numpy(), H),
                                _reorder(getattr(g, f"bias_hh_l{l}").detach().numpy(), H)])[None]
            hin, hout = f"h_{k}_{l}", f"hy_{k}_{l}"
            h_inputs.append((hin, H))
            h_outputs.append(hout)
            node("GRU", [inp, const(f"W{k}{l}", W), const(f"R{k}{l}", R), const(f"B{k}{l}", B), "", hin],
                 ["", hout], hidden_size=H, linear_before_reset=1)
            inp = hout  # Y_h is [1, 1, H] == next layer's [seq, batch, in]
        lin1, lin2 = net.head[0], net.head[2]
        node("MatMul", [inp, const(f"hw1_{k}", lin1.weight.detach().numpy().T)], [f"m1_{k}"])
        node("Add", [f"m1_{k}", const(f"hb1_{k}", lin1.bias.detach().numpy())], [f"a1_{k}"])
        node("Relu", [f"a1_{k}"], [f"r1_{k}"])
        node("MatMul", [f"r1_{k}", const(f"hw2_{k}", lin2.weight.detach().numpy().T / len(nets))], [f"m2_{k}"])
        preds.append(node("Add", [f"m2_{k}", const(f"hb2_{k}", lin2.bias.detach().numpy() / len(nets))], [f"p_{k}"]))
    if len(preds) == 1:
        node("Identity", preds, ["prediction"])
    else:
        node("Sum", preds, ["prediction"])
    node("Identity", ["z"], ["next_zprev"])

    inputs = [helper.make_tensor_value_info("features", F32, [1, 1, N_FEAT]),
              helper.make_tensor_value_info("zprev", F32, [1, 1, N_FEAT])]
    inputs += [helper.make_tensor_value_info(n, F32, [1, 1, H]) for n, H in h_inputs]
    outputs = [helper.make_tensor_value_info("prediction", F32, [1, 1, 2]),
               helper.make_tensor_value_info("next_zprev", F32, [1, 1, N_FEAT])]
    outputs += [helper.make_tensor_value_info(n, F32, [1, 1, H]) for n, (_, H) in zip(h_outputs, h_inputs)]
    graph = helper.make_graph(nodes, "connectome_gru", inputs, outputs, inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model, [n for n, _ in h_inputs], [H for _, H in h_inputs]


def export(ckpts, out_dir=SUB, check=True):
    nets = [load(Path(c)) for c in ckpts]
    model, h_names, h_sizes = build_graph(nets)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "model.onnx"
    onnx.save(model, str(path))
    (out_dir / "model_meta.json").write_text(json.dumps(
        {"hidden_inputs": h_names, "hidden_sizes": h_sizes, "members": [str(c) for c in ckpts]}))
    shutil.copy(Path(__file__).resolve().parent / "solution.py", out_dir / "solution.py")
    if check:
        parity(nets, out_dir)
    return path


def parity(nets, out_dir, T=400):
    """Step-by-step submission vs batched torch on a realistic sequence."""
    sys.path.insert(0, str(out_dir))
    import importlib
    import solution
    importlib.reload(solution)
    sys.path.pop(0)
    from common import VALID, SeqReader
    try:
        x = SeqReader(VALID).read(0)[0][:T]
    except Exception:
        x = np.cumsum(np.random.randn(T, N_FEAT).astype(np.float32) * 0.1, 0)
    xt = torch.from_numpy(x)[None]
    with torch.no_grad():
        ref = torch.stack([n(xt, n.init_state(1, "cpu"), xt[:, 0])[0] for n in nets]).mean(0)[0].numpy()

    class DP:  # minimal DataPoint
        def __init__(self, s, x):
            self.seq_ix, self.step_in_seq, self.need_prediction, self.state = 7, s, s >= 99, x
    m = solution.PredictionModel()
    out = np.array([m.predict(DP(s, x[s])) if s >= 99 else (m.predict(DP(s, x[s])), np.zeros(2))[1]
                    for s in range(T)])
    err = np.abs(out[99:] - np.clip(ref[99:], -2, 2)).max()
    size = (out_dir / "model.onnx").stat().st_size / 1e6
    print(f"exported {out_dir/'model.onnx'} ({size:.2f} MB), max |onnx-torch| = {err:.2e}")
    assert err < 1e-3, err


if __name__ == "__main__":
    export(sys.argv[1:])
