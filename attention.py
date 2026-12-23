import torch
import torch.nn as nn
from data import vocab_size, encode

class Head(nn.Module):
    def __init__(self, n_embd, head_size):
        super().__init__()
        self.query = nn.Linear(n_embd, head_size, bias=False)  # what am I looking for?
        self.key   = nn.Linear(n_embd, head_size, bias=False)  # what do I offer?
        self.value = nn.Linear(n_embd, head_size, bias=False)  # what do I share?

    def forward(self, x):
        T = x.shape[1]                                         # number of letters
        q, k, v = self.query(x), self.key(x), self.value(x)
        scores = q @ k.transpose(-2, -1) / k.shape[-1] ** 0.5  # match every Q with every K
        future = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(future, float("-inf"))     # hide later letters
        weights = scores.softmax(dim=-1)                       # scores -> percentages
        return weights @ v, weights                            # mix the values

if __name__ == "__main__":
    torch.manual_seed(0)
    x = nn.Embedding(vocab_size, 32)(torch.tensor([encode("shakesp")]))
    out, weights = Head(32, 16)(x)
    print("in:", x.shape, "out:", out.shape)
    print((weights[0] * 100).round().int())                    # attention in %
