import torch
import torch.nn as nn
from data import vocab_size, encode
from rope import rope

class Head(nn.Module):
    def __init__(self, n_embd, head_size, use_rope=False):
        super().__init__()
        self.query = nn.Linear(n_embd, head_size, bias=False)  # what am I looking for?
        self.key   = nn.Linear(n_embd, head_size, bias=False)  # what do I offer?
        self.value = nn.Linear(n_embd, head_size, bias=False)  # what do I share?
        self.use_rope = use_rope 
    def forward(self, x):
        T = x.shape[1]                                         # number of letters
        q, k, v = self.query(x), self.key(x), self.value(x)
        if self.use_rope:
            q, k = rope(q), rope(k)
        scores = q @ k.transpose(-2, -1) / k.shape[-1] ** 0.5  # match every Q with every K
        future = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(future, float("-inf"))     # hide later letters
        weights = scores.softmax(dim=-1)                       # scores -> percentages
        return weights @ v, weights      
class MultiHead(nn.Module):
    def __init__(self, n_embd, n_head,use_rope=False):
        super().__init__()
        assert n_embd % n_head == 0                      # must divide evenly
        self.heads = nn.ModuleList([Head(n_embd, n_embd // n_head, use_rope) for _ in range(n_head)])
        self.proj = nn.Linear(n_embd, n_embd)            # mixes the heads' notes

    def forward(self, x):
        out = torch.cat([h(x)[0] for h in self.heads], dim=-1)   # join side by side
        return self.proj(out)# mix the values


if __name__ == "__main__":
    torch.manual_seed(0)
    x = nn.Embedding(vocab_size, 32)(torch.tensor([encode("shakesp")]))
    out, weights = Head(32, 16)(x)
    print("in:", x.shape, "out:", out.shape)
    print((weights[0] * 100).round().int())       
    multi = MultiHead(32, 4)
    print("multi-head out:", multi(x).shape)
    for i, h in enumerate(multi.heads):
        print(f"head {i}: p looks at", (h(x)[1][0, -1] * 100).round().int().tolist())
    