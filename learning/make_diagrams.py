"""Draws the looping lesson GIFs. Run: python3 learning/make_diagrams.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from PIL import Image

OUT = Path(__file__).parent
BLUE, ORANGE, GREY, INK = "#2563eb", "#ea580c", "#d4d4d8", "#18181b"


def box(ax, x, y, w, h, label="", fill="white", color=INK, size=18):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=INK, lw=1.5))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=size, color=color)


def save(name, title, draw, steps, ms=120, hold=2500):
    """draw(ax, i) paints frame i. The last frame is held so it can be read."""
    frames = []
    for i in range(steps):
        fig, ax = plt.subplots(figsize=(9, 5), dpi=100)
        fig.subplots_adjust(0, 0, 1, 1)
        ax.set(xlim=(0, 10), ylim=(0, 5.555))
        ax.set_aspect("equal")
        ax.axis("off")
        ax.text(5, 5.1, title, ha="center", va="center", fontsize=17, weight="bold", color=INK)
        draw(ax, i)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
        plt.close(fig)
    times = [ms] * (steps - 1) + [hold]
    frames[0].save(OUT / name, save_all=True, append_images=frames[1:], duration=times, loop=0)
    print("made", name)


def caption(ax, text):
    ax.text(5, 0.45, text, ha="center", va="center", fontsize=14, color=INK)


def token(ax, i):
    for k, (ch, idx) in enumerate([("c", 41), ("a", 39), ("t", 58)]):
        p = np.clip((i - k * 8) / 6, 0, 1)
        x = 2.5 + k * 1.8
        if p > 0:
            box(ax, x, 4.0 - 1.0 * p, 1.4, 0.9, ch, size=24)
        if i >= 26 + k * 4:
            ax.annotate("", (x + 0.7, 2.15), (x + 0.7, 2.9), arrowprops=dict(arrowstyle="->", lw=2))
            box(ax, x, 1.2, 1.4, 0.9, str(idx), fill=BLUE, color="white", size=22)
    caption(ax, "Each character is swapped for its ID number")


def embedding(ax, i):
    rng = np.random.default_rng(3)
    table = rng.normal(0, 1, (5, 4)).round(1)
    table[2] = [0.2, -1.3, 0.7, 1.1]
    box(ax, 0.6, 2.35, 1.1, 0.8, "41", fill=BLUE, color="white", size=22)
    ax.text(1.15, 3.4, "token ID", ha="center", fontsize=12)
    ax.text(4.1, 4.4, "embedding table", ha="center", fontsize=12)
    for r in range(5):
        hit = r == 2 and i >= 10
        y = 3.6 - r * 0.6
        ax.text(2.7, y + 0.3, str(39 + r), ha="right", va="center", fontsize=12)
        for c in range(4):
            box(ax, 2.9 + c * 0.6, y, 0.6, 0.6, f"{table[r, c]:.1f}",
                fill=ORANGE if hit else "white", color="white" if hit else INK, size=11)
    if i >= 5:
        ax.annotate("", (2.35, 2.72), (1.75, 2.72), arrowprops=dict(arrowstyle="->", lw=2))
    if i >= 16:
        ax.annotate("", (6.3, 2.72), (5.4, 2.72), arrowprops=dict(arrowstyle="->", lw=2))
        for c in range(min(4, (i - 16) // 3 + 1)):
            box(ax, 6.5 + c * 0.75, 2.35, 0.75, 0.75, f"{table[2, c]:.1f}", fill=ORANGE, color="white", size=13)
        ax.text(8, 3.4, "its profile", ha="center", fontsize=12)
    caption(ax, "The ID picks one row: a list of learned numbers")


def attention(ax, i):
    words = ["The", "cat", "sat", "because", "it"]
    weights = [0.05, 0.70, 0.10, 0.05, 0.10]
    xs = [1.1, 2.9, 4.7, 6.7, 8.7]
    for k, (w, x) in enumerate(zip(words, xs)):
        shown = i >= 6 + k * 5
        fill = ORANGE if w == "it" else (BLUE if w == "cat" and i >= 32 else "white")
        box(ax, x - 0.75, 1.7, 1.5, 0.8, w, fill=fill, color="white" if fill != "white" else INK, size=16)
        if shown:
            if w != "it":
                ax.add_patch(FancyArrowPatch((8.7, 2.55), (x, 2.55), connectionstyle="arc3,rad=0.32",
                                             arrowstyle="-", lw=1 + weights[k] * 14, color=BLUE, alpha=0.75))
            ax.text(x, 1.35, f"{weights[k]:.0%}", ha="center", va="center", fontsize=14)
    caption(ax, 'How much "it" attends to each word (example numbers)')


def cache(ax, i):
    step = min(i, 5) + 1
    for x0, name in [(0.7, "Without cache"), (5.5, "With cache")]:
        ax.text(x0 + 1.9, 4.35, name, ha="center", fontsize=15)
        for k in range(step):
            new = name == "Without cache" or k == step - 1
            box(ax, x0 + k * 0.65, 2.7, 0.6, 0.9, str(k + 1), fill=ORANGE if new else GREY,
                color="white" if new else INK, size=15)
        total = step * (step + 1) // 2 if name == "Without cache" else step
        ax.text(x0 + 1.9, 1.7, f"tokens processed: {total}", ha="center", fontsize=15, weight="bold")
    caption(ax, "Orange = computed now    Grey = reused from the cache")


def rope(ax, i):
    for pos in range(5):
        x, turn = 1.2 + pos * 1.9, np.radians(min(i * 6, pos * 45))
        hot = i >= 32 and (pos in (1, 3) if i < 44 else pos in (2, 4))
        color = ORANGE if hot else BLUE
        ax.add_patch(Circle((x, 2.9), 0.75, facecolor="white", edgecolor=color, lw=2.5))
        ax.annotate("", (x + 0.68 * np.sin(turn), 2.9 + 0.68 * np.cos(turn)), (x, 2.9),
                    arrowprops=dict(arrowstyle="->", lw=3, color=color, shrinkA=0, shrinkB=0))
        ax.text(x, 1.8, f"position {pos}", ha="center", fontsize=13)
    if i < 32:
        caption(ax, "Each position turns the hand a bit further")
    else:
        pair = "1 and 3" if i < 44 else "2 and 4"
        caption(ax, f"Positions {pair}: 2 apart, so the angle between them is 90°")


def quadratic(ax, i):
    n = [2, 4, 8, 16][min(i // 8, 3)]
    filled = int(np.ceil(n * n * min((i % 8 + 1) / 6, 1))) if i < 32 else n * n
    side = 3.4 / 16
    for k in range(n * n):
        r, c = divmod(k, n)
        ax.add_patch(Rectangle((1.2 + c * side, 4.4 - (r + 1) * side), side, side,
                               facecolor=BLUE if k < filled else "white", edgecolor=GREY, lw=0.6))
    ax.text(7.2, 3.3, f"{n} tokens", ha="center", fontsize=20)
    ax.text(7.2, 2.4, f"{n} × {n} = {n * n}", ha="center", fontsize=24, weight="bold", color=BLUE)
    ax.text(7.2, 1.75, "comparisons", ha="center", fontsize=15)
    caption(ax, "Double the tokens, four times the comparisons")


def embedding_training(ax, i):
    rows = [[0.20, -1.30, 0.70, 1.10], [0.23, -1.26, 0.66, 1.12], [0.26, -1.22, 0.62, 1.14]]
    nudges = (i >= 5) + (i >= 7)               # how many times row 41 has been updated
    chance = [20, 35, 50][(i >= 6) + (i >= 8)]
    changing = i in (5, 7)

    ax.text(1.0, 4.3, "token", ha="center", fontsize=12)
    box(ax, 0.55, 3.2, 0.9, 0.8, "c", size=22)
    if i >= 1:
        ax.annotate("", (2.1, 3.6), (1.5, 3.6), arrowprops=dict(arrowstyle="->", lw=2))
        ax.text(2.6, 4.3, "ID", ha="center", fontsize=12)
        box(ax, 2.15, 3.2, 0.9, 0.8, "41", fill=BLUE, color="white", size=20)

    ax.text(6.2, 4.5, "embedding table", ha="center", fontsize=12)
    table = [[0.50, -0.20, 1.40, 0.30], [-0.90, 0.80, 0.10, -1.10], rows[nudges]]
    for r, values in enumerate(table):
        y = 3.75 - r * 0.55
        hit = r == 2 and i >= 2
        ax.text(4.45, y + 0.27, str(39 + r), ha="right", va="center", fontsize=12)
        for c, v in enumerate(values):
            fill = (BLUE if changing else ORANGE) if hit else "white"
            box(ax, 4.6 + c * 0.8, y, 0.8, 0.55, f"{v:.2f}", fill=fill, color="white" if hit else INK, size=12)
    if i >= 2:
        ax.annotate("", (4.05, 2.95), (3.1, 3.4), arrowprops=dict(arrowstyle="->", lw=2))

    if i >= 3:
        ax.annotate("", (2.2, 2.1), (4.5, 2.7), arrowprops=dict(arrowstyle="->", lw=2))
        ax.text(2.1, 0.95, "embedding of c", ha="center", va="center", fontsize=12)
        for c, v in enumerate(rows[nudges]):
            box(ax, 0.5 + c * 0.8, 1.25, 0.8, 0.65, f"{v:.2f}", fill=BLUE if changing else ORANGE,
                color="white", size=12)
    if i >= 4:
        ax.annotate("", (5.2, 1.58), (3.9, 1.58), arrowprops=dict(arrowstyle="->", lw=2))
        ax.text(7.3, 2.1, f'chance next is "a": {chance}%', ha="center", va="center", fontsize=13)
        ax.add_patch(Rectangle((5.4, 1.3), 3.8, 0.45, facecolor="white", edgecolor=INK, lw=1.5))
        ax.add_patch(Rectangle((5.4, 1.3), 3.8 * chance / 100, 0.45, facecolor=BLUE))

    steps = ["Start with a character", "Swap it for its ID", "The ID picks row 41", "Copy out that row: the embedding",
             'Predict the next character (right answer: "a")', "Training nudges row 41 a little",
             "The prediction improves", "Nudge it again", "Repeat thousands of times (example numbers)"]
    caption(ax, steps[i])


def multi_head(ax, i):
    # Real output of attention.py: how each head shares the 100 points of "p"
    heads = [[13, 18, 13, 18, 14, 13, 12], [17, 7, 18, 13, 12, 17, 16],
             [12, 11, 18, 14, 14, 12, 18], [8, 17, 21, 11, 22, 8, 13]]
    colors = [BLUE, ORANGE, "#16a34a", "#9333ea"]
    for c, ch in enumerate("shakesp"):
        box(ax, 1.6 + c * 0.62, 4.1, 0.62, 0.5, ch, fill=INK if c == 6 else "white",
            color="white" if c == 6 else INK, size=15)
    for h in range(min(i, 4)):
        y = 3.4 - h * 0.62
        ax.text(1.45, y + 0.27, f"head {h}", ha="right", va="center", fontsize=12)
        for c, pct in enumerate(heads[h]):
            box(ax, 1.6 + c * 0.62, y, 0.62, 0.55, str(pct), fill=(colors[h], pct / 30), size=12)
        ax.annotate("", (6.95, y + 0.27), (6.05, y + 0.27), arrowprops=dict(arrowstyle="->", lw=2, color=colors[h]))
        box(ax, 7.0, y, 1.9, 0.55, "8 numbers", fill=colors[h], color="white", size=12)
    if i == 5:
        for c in (0, 5):
            ax.add_patch(Rectangle((1.6 + c * 0.62, 1.5), 0.62, 3.15, fill=False, edgecolor="#dc2626", lw=4))
    if i == 6:
        for h in range(4):
            box(ax, 1.8 + h * 1.6, 0.8, 1.6, 0.45, "8", fill=colors[h], color="white", size=13)
    if i == 7:
        box(ax, 1.8, 0.8, 6.4, 0.45, "32 numbers for p, mixed", fill=INK, color="white", size=13)

    steps = ['"p" looks back at every letter, and itself', "Head 0 shares its 100 points", "Head 1 shares them differently",
             "Head 2 has its own Q and K too", "Head 3 as well", 'Both "s" columns match: no head knows position',
             "Join the four results: 4 × 8 = 32", "proj mixes them into one result"]
    caption(ax, steps[i])


def cache_flow(ax, i):
    word = "shakespere"
    total = 7 + max(i - 1, 0)                      # letters processed so far
    new_from = 0 if i <= 1 else total - 1          # which ones are being worked on now
    shown = 7 if i == 0 else total
    for c in range(shown):
        new = i > 0 and c >= new_from
        box(ax, 1.7 + c * 0.75, 3.7, 0.7, 0.7, word[c], fill=ORANGE if new else "white",
            color="white" if new else INK, size=18)
        if i > 0:
            box(ax, 1.7 + c * 0.75, 2.2, 0.7, 0.7, "K V", fill=ORANGE if new else GREY,
                color="white" if new else INK, size=11)
            if new:
                ax.annotate("", (2.05 + c * 0.75, 2.95), (2.05 + c * 0.75, 3.65),
                            arrowprops=dict(arrowstyle="->", lw=2, color=ORANGE))
    ax.text(1.5, 4.05, "letters", ha="right", va="center", fontsize=13)
    ax.text(1.5, 2.55, "cache", ha="right", va="center", fontsize=13)
    if i > 0:
        ax.text(5, 1.4, f"worked on now: {total - new_from}     reused: {new_from}", ha="center", va="center",
                fontsize=16, weight="bold")
    steps = ["You type shakesp", "Prefill: work on all 7 letters once and save their K and V",
             'Decode: only "e" is new, the other 7 are reused', 'Decode: only "r" is new', 'Decode: only "e" is new again']
    caption(ax, steps[i])


if __name__ == "__main__":
    save("1_token.gif", "Token: text becomes numbers", token, 38)
    save("2_embedding.gif", "Embedding: a number becomes a profile", embedding, 30)
    save("3_attention.gif", "Self-attention: which words matter?", attention, 36)
    save("4_kv_cache.gif", "KV cache: don't redo old work", cache, 6, ms=1100)
    save("5_rope.gif", "RoPE: position becomes rotation", rope, 56)
    save("6_quadratic.gif", "Quadratic growth: T × T", quadratic, 33, ms=200)
    save("7_embedding_training.gif", "How an ID becomes learned numbers", embedding_training, 9, ms=1600, hold=3500)
    save("8_multi_head.gif", "Multi-head attention: four heads, one answer", multi_head, 8, ms=1800, hold=3500)
    save("9_kv_cache_flow.gif", "KV cache: prefill once, then one letter at a time", cache_flow, 5, ms=2200, hold=3500)
