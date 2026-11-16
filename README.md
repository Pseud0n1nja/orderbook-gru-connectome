# Reading the Order Book — a fast, stateful GRU for Wunder Fund's *Alpha Connectome* challenge

Predicting short-term price moves from live limit-order-book data, one tick at a time,
under a hard **1 CPU core / 60 minute** inference budget.

| | Global Weighted Pearson on the full validation set (1,873 sequences, 37.5M rows) | Inference cost per row* |
|---|---:|---:|
| Official baseline (vanilla GRU) | 0.6171 | 20.4 µs |
| **This project** (GRU + delta inputs, trained on the metric) | **0.6604** (+0.043) | 26.9 µs |

<sub>*Measured on an Apple M4, single thread, ONNX Runtime 1.23. Full 39.4M-row test set ≈ 18 min on that machine.
The model trained for just one epoch (~20 minutes on the laptop GPU) before I stopped it.</sub>

> **Status:** I built this right after the competition (Sep 11 – Nov 15, 2026) closed to submissions,
> as a practice run for future Wunder Fund challenges. Every score here comes from the
> organisers' own metric code run on their labelled validation set. None of them is a leaderboard result.

---

## 1. The problem, in plain English

Imagine two market stalls selling closely related goods. Above each stall hangs a **price board**:

* the 11 prices people are currently willing to **buy** at, and how much they want at each price;
* the 11 prices people are willing to **sell** at, and how much is on offer at each;
* a short list of the **trades that just happened**.

That board is called a **limit order book**. It changes many times a second.

At every moment you get a snapshot of **both** stalls' boards, 112 numbers in all, and you must
guess **where stall #1's price is about to go**. The organisers don't say exactly what is being
predicted. They give two hidden "future movement" scores, `t0` and `t1`, and you predict both.

The data comes as "days" (sequences) of 20,000 consecutive snapshots:

```
step:      0 ........ 98 | 99 ........................................... 19,999
           warm-up (watch)| predict t0, t1 at every step, using only the past
```

Three rules make it interesting:

1. **No peeking.** Your code receives one snapshot at a time and must answer before seeing the next.
   It works like a live trading system, not a spreadsheet.
2. **Fresh start every day.** When a new sequence begins, you have to forget everything.
3. **Tiny compute budget.** 39.4 million snapshots, **one CPU core, 60 minutes**. That is
   **~91 microseconds per answer**, including all overhead. Big models are out.

### How you are graded

The score is a **correlation**: do your guesses go up when the truth goes up, and down when it goes down?
1.0 would be perfect, 0 is random. The "weighted" part means **every moment counts in proportion to how
big the true move was**. Calling the large moves correctly matters far more than the tiny wiggles.

$$
\rho_k=\frac{\sum_i w_i (y_i-\bar y)(\hat y_i-\bar{\hat y})}
{\sqrt{\sum_i w_i (y_i-\bar y)^2\;\sum_i w_i (\hat y_i-\bar{\hat y})^2}},\quad
w_i = |y_i|,\qquad \text{score}=\tfrac12(\rho_{t0}+\rho_{t1})
$$

(targets and predictions are clipped to [-2, 2]; all scored rows from all sequences are pooled together)

For context, markets are mostly noise. The top ~35 teams on the public board were within 0.007 of
each other, around 0.670–0.678.

---

## 2. The approach at a glance

```mermaid
flowchart LR
    A["Snapshot t<br/>(112 numbers)"] --> B["Prepare inputs<br/>levels + change since t-1<br/>scaled & clipped"]
    P["Previous snapshot<br/>(remembered)"] --> B
    B --> C["GRU layer 1<br/>(128-unit memory)"]
    C --> D["GRU layer 2<br/>(128-unit memory)"]
    D --> E["Small head<br/>128 → 64 → 2"]
    E --> F["Guess for t0, t1"]
    C -. "memory carried<br/>to next tick" .-> C
    D -. "memory carried<br/>to next tick" .-> D
```

In words: **keep a running memory of what the order book has been doing, update it with every
new snapshot, and read a prediction off that memory.** Five decisions made the difference.

### Decision 1: Look at the data before modelling

A quick scan (`src/explore.py`) changed several plans:

| Finding | What it meant |
|---|---|
| All 112 features already sit in roughly [-2.4, 2.4] (with a -5.2 "missing" marker) | They're pre-normalised, so no log transforms are needed. That kept the inference graph smaller. |
| Price-like features barely vary (std ≈ 0.03) but their **tick-to-tick changes** correlate with the targets | Feed the model *changes*, not just levels |
| Targets are smooth: autocorrelation 0.97 at lag 1, 0.5 at lag 100, ~0 at lag 1,000 | The model needs a memory of a few hundred ticks |
| `t0` and `t1` are strongly anti-correlated (-0.77) | One shared model with two outputs |
| ~25% of target values are exactly 0 | Those rows carry zero weight in the score |

### Decision 2: Give the model "what changed", not just "what is"

A doctor learns more from *"your temperature rose 2° since this morning"* than from *"your temperature is 39°"*.
Same here. Each tick the model sees the current snapshot **and the difference from the previous snapshot**
(224 inputs), each scaled to a common range and clipped at ±8 to tame rare spikes. The previous
snapshot is simply carried along as part of the model's state, so this costs almost nothing at inference.

### Decision 3: A GRU, because the task is a stream

A **GRU** (Gated Recurrent Unit) is a neural network with a small internal notebook (128 numbers).
At every tick it reads the new snapshot, decides what to overwrite in the notebook and what to keep,
and makes its guess from the notebook. That fits the rules exactly: constant work per tick, only
past information, and a reset is just a blank notebook. Two stacked GRU layers feed a tiny
128 → 64 → 2 output head.

### Decision 4: Train on the score itself, the way it will be used

* **Loss = the competition metric.** Instead of the usual "squared error", the training loss is the
  negative weighted Pearson correlation computed over each batch (`wp_loss` in `src/common.py`).
  The model is optimised for exactly what is graded, including the extra weight on big moves.
* **Train the way it runs.** Sequences are fed in full, start to finish, in chunks of 1,000 ticks, with
  the memory handed from one chunk to the next (truncated back-propagation through time). The model
  never sees a situation in training that it won't see live. The first 99 warm-up ticks are excluded from the loss.
* **Read data straight from Parquet.** Each sequence is one Parquet row group, so a background loader
  decodes 256 whole sequences per batch. Nothing extra is written to disk (the training file alone is 29 GB).

### Decision 5: Make it fast by hand-building the inference graph

With one row at a time, the arithmetic is cheap. **Each operation's fixed overhead is what
dominates.** My first draft, exported with PyTorch's standard exporter, produced 46 graph operations and cost **36.6 µs/row**,
already 80% slower than the baseline. So `src/export.py` writes the ONNX graph by hand instead:

* preprocessing is just `Sub → Concat → Mul → Add → Clip`;
* the two GRU layers are native ONNX `GRU` ops (weights re-ordered from PyTorch's gate layout),
  each layer's state output wired directly into the next layer, with no reshapes or transposes;
* the head is two `MatMul + Add` pairs with a `Relu`.

That brought it to **15 operations (3 of them free `Identity` pass-throughs) and 26.9 µs/row**, with outputs matching PyTorch to 1e-6.

| Version | Graph ops | µs / row |
|---|---:|---:|
| Official baseline | ~10 | 20.4 |
| First draft, PyTorch's standard ONNX exporter (also had extra preprocessing) | 46 | 36.6 |
| Final model, hand-built ONNX graph | 15 | **26.9** |

---

## 3. Results

| Model | Valid (first 400 seqs) | Valid (all 1,873 seqs) |
|---|---:|---:|
| Official baseline GRU | 0.6306 | 0.6171 |
| This model, ½ epoch | 0.6670 | — |
| This model, 1 epoch (submitted package) | **0.6740** | **0.6604** |

The `submission/` package was also scored **row by row through the platform's interface**
(`src/score_submission.py`, using the organisers' `GlobalAccumulator`). On the first 40 validation
sequences it scores 0.697, confirming the exported model behaves like the trained one.

Training curve (`runs/gru128_d/log.txt`): validation was still climbing when I stopped at one epoch, so
the planned 4 epochs would very likely have scored higher.

---

## 4. Repository layout

```
.
├── src/
│   ├── common.py            data reader (one Parquet row group = one sequence), streaming metric, WP loss
│   ├── model.py             the stateful GRU (input scaling + delta features built in)
│   ├── train.py             full-sequence truncated-BPTT training on the Apple-silicon GPU (MPS)
│   ├── evaluate.py          fast batched Global WP of a checkpoint on the whole validation set
│   ├── export.py            hand-built minimal ONNX graph + PyTorch parity check → submission/
│   ├── solution.py          submission template (PredictionModel.predict, one session.run per row)
│   ├── score_submission.py  platform-style row-by-row scoring + timing of a submission folder
│   └── explore.py           data summary used for Decision 1
├── submission/              ready-to-zip solution: solution.py, model.onnx (1 MB), model_meta.json
├── runs/gru128_d/           config, arguments and training log of the reported model
├── scripts/get_data.sh      downloads the official starter pack (not included here)
└── requirements.txt
```

## 5. Reproduce

```bash
# 1. environment (Python 3.11 to match the scorer; plain `python3.11 -m venv` + pip works too)
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt

# 2. data: ~34 GB official starter pack, streamed and unpacked in place
./scripts/get_data.sh

# 3. train (≈20 min per epoch on an M4 MacBook; checkpoints in runs/<name>/)
.venv/bin/python src/train.py --name gru128_d --batch 256 --chunk 1000 --epochs 4 --workers 3

# 4. score on the full validation set
.venv/bin/python src/evaluate.py runs/gru128_d/best.pt

# 5. export to ONNX, check it platform-style, and zip
.venv/bin/python src/export.py runs/gru128_d/best.pt
.venv/bin/python src/score_submission.py submission --n 50
cd submission && zip -r ../submission.zip solution.py model.onnx model_meta.json
```

## 6. What I would try next

1. **Train longer.** Finish the planned 4 epochs with a cosine learning-rate decay. Validation was still rising.
2. **Use all the labelled data.** Retrain on train + validation (+18% data) for a final model.
3. **Train faster with random windows.** On the laptop GPU, time is governed by the number of sequential ticks, not
   the batch size. Training on random 4,000-tick windows (with a short burn-in) allows ~4× larger batches.
4. **Seed averaging within the speed budget.** Two 96-unit models in one graph cost ~39 µs/row, which is affordable on a fast
   scoring CPU but tight on a slow one.
5. **Check robustness on other splits.** Score held-out training sequences as well as the official validation mask,
   so the model isn't tuned to the visible subset.

## Notes

* The competition data and starter kit belong to Wunder Fund and are **not** included. Download them with `scripts/get_data.sh`.
* Competition page: <https://wundernn.io/connectome>.
