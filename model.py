import torch
import torch.nn as nn
from attention import MultiHead
from data import vocab_size, encode, decode
class MLP(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),   # 32 -> 128: more room to think
            nn.GELU(),                       # keep useful signals, shrink the others
            nn.Linear(4 * n_embd, n_embd),   # 128 -> 32: back to normal size
        )

    def forward(self, x):
        return self.net(x)
    
class Block(nn.Module):
    def __init__(self, n_embd, n_head, use_rope=False):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = MultiHead(n_embd, n_head, use_rope)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(n_embd)

    def forward(self, x, cache=None):
        x = x + self.attn(self.ln1(x), cache)   # collect clues
        x = x + self.mlp(self.ln2(x))    # think about them
        return x
    
class GPT(nn.Module):
    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size, use_rope=False):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, n_embd)    # which letter is it?
        self.pos = None if use_rope else nn.Embedding(block_size, n_embd)    # where is it?
        self.blocks = nn.Sequential(*[Block(n_embd, n_head, use_rope) for _ in range(n_layer)])
        self.ln = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size)      # 32 numbers -> 65 scores

    def new_cache(self):                               # one empty cache per head, per block
        return [[{} for _ in block.attn.heads] for block in self.blocks]

    def forward(self, ids, cache=None):
        T = ids.shape[1]
        past = cache[0][0]["k"].shape[1] if cache and cache[0][0] else 0
        x = self.tok(ids)
        if self.pos is not None:
            x = x + self.pos(torch.arange(past, past + T, device=ids.device))
        for i, block in enumerate(self.blocks):
            x = block(x, cache[i] if cache is not None else None)
        return self.head(self.ln(x))
    
if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(1, 7, 32)                # stand-in for "shakesp"
    mlp = MLP(32)
    print("in:", x.shape, "out:", mlp(x).shape)

    changed = x.clone()
    changed[0, 0] = 0                        # wipe out the first letter
    same = torch.allclose(mlp(x)[0, -1], mlp(changed)[0, -1])
    print("last letter unchanged:", same)
    block = Block(32, 4)
    print("block out:", block(x).shape)
    same = torch.allclose(block(x)[0, -1], block(changed)[0, -1])
    print("block, last letter unchanged:", same)
    gpt = GPT(vocab_size, n_embd=32, n_head=4, n_layer=2, block_size=64)
    ids = torch.tensor([encode("shakesp")])
    scores = gpt(ids)
    print("gpt out:", scores.shape)
    top, idx = scores[0, -1].softmax(-1).topk(3)
    for chance, i in zip(top.tolist(), idx.tolist()):
        print(f"  next letter {decode([i])!r}: {chance:.1%}")
    rope_gpt = GPT(vocab_size, 32, 4, 2, 64, use_rope=True)
    print("rope gpt out:", rope_gpt(ids).shape)
    count = lambda m: sum(p.numel() for p in m.parameters())
    print("numbers to learn:", count(gpt), "normal vs", count(rope_gpt), "rope")
