"""Measure the KV cache speedup and the quadratic growth of attention, then draw both charts."""
import time
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from attention import Head
from data import vocab_size
from model import GPT

OUT = Path(__file__).parent / "results"
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
CHECKPOINTS = [64, 128, 256, 384, 512]
LENGTHS = [256, 512, 1024, 2048, 4096]

# ---------- 1. KV cache ----------
@torch.no_grad()
def writing_times(model, use_cache):
    """Seconds needed to write 64, 128, ... letters. Always picks the top letter."""
    ids, cache, times = torch.zeros(1, 1, dtype=torch.long), model.new_cache(), []
    start = time.perf_counter()
    for n in range(1, CHECKPOINTS[-1] + 1):
        scores = model(ids[:, -1:], cache) if use_cache else model(ids)
        ids = torch.cat([ids, scores[:, -1:].argmax(-1)], dim=1)
        if n in CHECKPOINTS:
            times.append(time.perf_counter() - start)
    return times

def measure_cache():
    # Same size as the trained model, but with room for 512 letters. Speed doesn't depend on training.
    model = GPT(vocab_size, 128, 4, 4, CHECKPOINTS[-1], use_rope=True).eval()
    runs = {True: [], False: []}
    for _ in range(3):
        for use_cache in runs:
            runs[use_cache].append(writing_times(model, use_cache))
    without, with_cache = [[median(t) for t in zip(*runs[c])] for c in (False, True)]
    print("\nWriting letters, median of 3 runs")
    print(f"{'letters':>8}{'no cache':>12}{'cache':>10}{'speedup':>10}")
    for n, a, b in zip(CHECKPOINTS, without, with_cache):
        print(f"{n:>8}{a:>11.2f}s{b:>9.2f}s{a / b:>9.1f}x")
    return without, with_cache

# ---------- 2. Quadratic growth ----------
def my_attention(head, x):
    return head(x)[0]

def fast_attention(head, x):                       # same maths, using PyTorch's built-in version
    q, k, v = [layer(x)[:, None] for layer in (head.query, head.key, head.value)]
    return F.scaled_dot_product_attention(q, k, v, is_causal=True)[:, 0]

def seconds(fn, head, x):
    times = []
    with torch.no_grad():
        for i in range(8):
            start = time.perf_counter()
            fn(head, x)
            if i:                                  # skip the first run: it is a warm-up
                times.append(time.perf_counter() - start)
    return median(times)

def training_memory(fn, head, x):
    """Bytes PyTorch keeps after the forward pass so it can work out the gradients."""
    kept = {}
    def remember(t):
        kept[t.untyped_storage().data_ptr()] = t.untyped_storage().nbytes()
        return t
    with torch.autograd.graph.saved_tensors_hooks(remember, lambda t: t):
        out = fn(head, x)                          # keep `out` alive, so nothing is freed early
    return sum(kept.values())

def measure_growth():
    head = Head(32, 32)
    results = {}
    print("\nOne attention head")
    print(f"{'letters':>8}{'my time':>12}{'fast time':>12}{'my memory':>13}{'fast memory':>13}")
    for T in LENGTHS:
        x = torch.randn(1, T, 32)
        assert torch.allclose(my_attention(head, x), fast_attention(head, x), atol=1e-4)
        row = [f(fn, head, x) for f in (seconds, training_memory) for fn in (my_attention, fast_attention)]
        results[T] = row
        print(f"{T:>8}{row[0] * 1e3:>10.2f}ms{row[1] * 1e3:>10.2f}ms{row[2] / 1e6:>11.2f}MB{row[3] / 1e6:>11.2f}MB")
    return [list(column) for column in zip(*results.values())]

# ---------- 3. Charts ----------
def lines(ax, x, series, title, ylabel):
    for (name, y), color in zip(series, (ORANGE, BLUE)):
        ax.plot(x, y, color=color, lw=2, marker="o", ms=7, mec="white", mew=1.5, label=name, clip_on=False)
        ax.annotate(f"{y[-1]:.2g}" if y[-1] < 10 else f"{y[-1]:.0f}", (x[-1], y[-1]), xytext=(9, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=11)
    ax.set_title(title, loc="left", fontsize=13, weight="bold", color=INK, pad=12)
    ax.set_xlabel("Text length (letters)", color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)
    ax.set_xticks([n for n in x if n >= x[-1] / 4])         # short lengths would overlap
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    ax.tick_params(colors=MUTED, length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.legend(frameon=False, loc="upper left", labelcolor=INK)

if __name__ == "__main__":
    torch.manual_seed(0)
    OUT.mkdir(exist_ok=True)
    without, with_cache = measure_cache()
    my_time, fast_time, my_mem, fast_mem = measure_growth()

    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150, layout="constrained")
    lines(ax, CHECKPOINTS, [("Without cache", without), ("With KV cache", with_cache)],
          "Time to write text, with and without a KV cache", "Seconds")
    fig.savefig(OUT / "kv_cache_speed.png")

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150, layout="constrained")
    names = ("My attention", "PyTorch built-in")
    lines(left, LENGTHS, list(zip(names, [[t * 1e3 for t in y] for y in (my_time, fast_time)])),
          "Time for one attention head", "Milliseconds")
    lines(right, LENGTHS, list(zip(names, [[m / 1e6 for m in y] for y in (my_mem, fast_mem)])),
          "Memory kept for training", "Megabytes")
    fig.savefig(OUT / "attention_growth.png")
    print("\nsaved charts in", OUT.name + "/")
