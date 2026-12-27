"""Test the bigram, normal GPT and RoPE GPT on the same text. Lower loss is better."""
import math

import torch
import torch.nn.functional as F
from data import vocab_size, train_data, get_batch
from model import GPT

BATCHES, BATCH_SIZE, BLOCK_SIZE = 100, 32, 64

def load_gpt(path):
    saved = torch.load(path, map_location="cpu")
    model = GPT(**saved["config"])
    model.load_state_dict(saved["model"])
    return model.eval()

def make_bigram():
    counts = torch.ones(vocab_size, vocab_size)              # start at 1 so no chance is 0
    pairs = (train_data[:-1], train_data[1:])                # (current, next)
    counts.index_put_(pairs, torch.ones(len(train_data) - 1), accumulate=True)
    log_chances = (counts / counts.sum(dim=1, keepdim=True)).log()
    return lambda x: log_chances[x]                          # one row per letter

@torch.no_grad()                                             # only measuring, not training
def average_loss(model, batches):
    losses = [F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item() for x, y in batches]
    return sum(losses) / len(losses)

if __name__ == "__main__":
    torch.manual_seed(1)
    # Pick the text once, so every model answers exactly the same questions
    train, val = [[get_batch(s, BATCH_SIZE, BLOCK_SIZE) for _ in range(BATCHES)] for s in ("train", "val")]
    models = {
        "Bigram": make_bigram(),
        "GPT, learned positions": load_gpt("model.pt"),
        "GPT, RoPE": load_gpt("model_rope.pt"),
    }
    print(f"{'model':<24}{'train':>8}{'val':>8}")
    print(f"{'Blind guessing':<24}{math.log(vocab_size):>8.3f}{math.log(vocab_size):>8.3f}")
    for name, model in models.items():
        print(f"{name:<24}{average_loss(model, train):>8.3f}{average_loss(model, val):>8.3f}")
