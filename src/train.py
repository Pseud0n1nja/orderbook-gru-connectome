"""Train the stateful GRU with truncated BPTT over full 20k-step sequences.

Loss is the competition metric itself (negative batch Weighted Pearson),
validation is the exact Global WP on valid.parquet's scoring mask.

Example:
  .venv/bin/python src/train.py --name h128 --epochs 6
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch

from common import RUNS, TRAIN, VALID, SEQ_LEN, WARMUP, SeqDataset, SeqReader, WP, wp_loss
from model import Net

LOG_GROUPS = ()  # features arrive pre-normalised to ~[-2.4, 2.4]; no log needed


def fit_stats(net: Net, n_seq=48, seed=0):
    """Per-feature robust centre/scale for levels and row-to-row deltas."""
    from common import FEATURE_COLUMNS
    rng = np.random.default_rng(seed)
    reader = SeqReader(TRAIN)
    idx = rng.choice(reader.n, n_seq, replace=False)
    xs = np.concatenate([reader.read(int(i))[0][::4] for i in idx])          # levels
    ds = np.concatenate([np.diff(reader.read(int(i))[0], axis=0)[::4] for i in idx[:16]])
    log_mask = np.array([any(c.split("_")[1].startswith(g) and c.split("_")[1][len(g):].isdigit()
                             for g in LOG_GROUPS) if "_" in c else False
                         for c in FEATURE_COLUMNS], dtype=np.float32)
    net.log_mask.copy_(torch.from_numpy(log_mask))
    z = net.transform(torch.from_numpy(xs)).numpy()
    mu = np.median(z, 0)
    sd = np.percentile(z, 75, 0) - np.percentile(z, 25, 0)
    sd = np.where(sd < 1e-6, z.std(0) + 1e-6, sd / 1.349)
    # deltas of the transformed series
    xd = torch.from_numpy(np.concatenate([reader.read(int(i))[0] for i in idx[:8]]))
    zd = np.diff(net.transform(xd).numpy(), axis=0)
    dsd = zd.std(0) + 1e-6
    net.mu.copy_(torch.from_numpy(mu.astype(np.float32)))
    net.sd.copy_(torch.from_numpy(sd.astype(np.float32)))
    net.dsd.copy_(torch.from_numpy(dsd.astype(np.float32)))


@torch.no_grad()
def evaluate(net, dev, n_seq=None, batch=64, chunk=5000, workers=6):
    reader = SeqReader(VALID, with_mask=True)
    idx = range(reader.n if n_seq is None else min(n_seq, reader.n))
    dl = torch.utils.data.DataLoader(SeqDataset(VALID, idx, with_mask=True), batch_size=batch,
                                     num_workers=workers, prefetch_factor=1)
    net.eval()
    acc = WP()
    for b in dl:
        x, y, m = b["x"], b["y"], b["m"]
        B = x.shape[0]
        h = net.init_state(B, dev)
        prev = x[:, 0].to(dev).float()
        preds = []
        for c in range(0, SEQ_LEN, chunk):
            xc = x[:, c:c + chunk].to(dev).float()
            p, h = net(xc, h, prev)
            prev = xc[:, -1]
            preds.append(p.float().cpu())
        p = torch.cat(preds, 1)
        m[:, :WARMUP] = False
        acc.add(y[m].numpy(), p[m].numpy())
    net.train()
    return acc.result()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--head", type=int, default=64)
    ap.add_argument("--no-delta", action="store_true")
    ap.add_argument("--epochs", type=float, default=6)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--n-train", type=int, default=None, help="limit #train sequences")
    ap.add_argument("--use-valid", action="store_true", help="also train on valid (final fit)")
    ap.add_argument("--eval-seq", type=int, default=400)
    ap.add_argument("--evals-per-epoch", type=int, default=2)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    cfg = dict(hidden=args.hidden, layers=args.layers, head=args.head, use_delta=not args.no_delta)
    (out / "config.json").write_text(json.dumps(cfg))

    net = Net(args.hidden, args.layers, args.head, use_delta=not args.no_delta)
    fit_stats(net, seed=args.seed)
    net.to(dev)

    n_tr = SeqReader(TRAIN).n
    tr_idx = np.arange(n_tr if args.n_train is None else args.n_train)
    sets = [SeqDataset(TRAIN, tr_idx)]
    if args.use_valid:
        sets.append(SeqDataset(VALID, range(SeqReader(VALID).n)))
    ds = torch.utils.data.ConcatDataset(sets)
    gen = torch.Generator().manual_seed(args.seed)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True, drop_last=True,
                                     num_workers=args.workers, prefetch_factor=1,
                                     persistent_workers=True, generator=gen)
    chunks = math.ceil(SEQ_LEN / args.chunk)
    total_steps = int(args.epochs * len(dl) * chunks)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
    warm = min(300, total_steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1, s / total_steps))))

    step, best, t0 = 0, -1, time.time()
    eval_every = max(1, len(dl) // args.evals_per_epoch)
    log = open(out / "log.txt", "a")

    def say(msg):
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    say(f"params={sum(p.numel() for p in net.parameters())} batches/epoch={len(dl)} total_steps={total_steps}")
    done = False
    epoch = 0
    while not done:
        run_loss, nb = 0.0, 0
        for bi, b in enumerate(dl):
            x, y = b["x"], b["y"]
            B = x.shape[0]
            h = net.init_state(B, dev)
            prev = x[:, 0].to(dev).float()
            for c in range(0, SEQ_LEN, args.chunk):
                xc = x[:, c:c + args.chunk].to(dev, non_blocking=True).float()
                yc = y[:, c:c + args.chunk].to(dev, non_blocking=True)
                T = xc.shape[1]
                valid = (torch.arange(c, c + T, device=dev) >= WARMUP).expand(B, T).reshape(-1)
                pred, h = net(xc, h, prev)
                loss = wp_loss(pred.reshape(-1, 2), yc.reshape(-1, 2), valid)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
                h = h.detach()
                prev = xc[:, -1]
                step += 1
                run_loss += loss.item()
                nb += 1
                if step >= total_steps:
                    done = True
                    break
            if (bi + 1) % 10 == 0:
                say(f"ep {epoch} batch {bi+1}/{len(dl)} step {step} train_wp {-run_loss/nb:.4f} "
                    f"lr {sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s")
                run_loss, nb = 0.0, 0
            if args.eval_seq > 0 and ((bi + 1) % eval_every == 0 or done):
                r = evaluate(net, dev, args.eval_seq)
                say(f"EVAL ep {epoch} step {step} valid[{args.eval_seq}] {r} {time.time()-t0:.0f}s")
                torch.save(net.state_dict(), out / "last.pt")
                if r["wp"] > best:
                    best = r["wp"]
                    torch.save(net.state_dict(), out / "best.pt")
            if done:
                break
        epoch += 1
    say(f"done best={best:.5f}")


if __name__ == "__main__":
    main()
