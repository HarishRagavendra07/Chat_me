import torch
import torch.nn.functional as F
from data import vocab_size, get_batch, encode, decode
from model import GPT
import sys
use_rope = "--rope" in sys.argv


torch.manual_seed(0)
device = "mps" if torch.backends.mps.is_available() else "cpu"   # use the Mac's GPU
block_size, batch_size = 64, 32
config = dict(vocab_size=vocab_size, n_embd=128, n_head=4, n_layer=4, block_size=block_size, use_rope=use_rope)
model = GPT(**config).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

def get_loss(split):
    x, y = get_batch(split, batch_size, block_size)
    scores = model(x.to(device))                                         # 1. guess
    return F.cross_entropy(scores.flatten(0, 1), y.to(device).flatten()) # 2. check

@torch.no_grad()                                                         # only measuring
def report(step):
    train, val = [sum(get_loss(s).item() for _ in range(20)) / 20 for s in ("train", "val")]
    chances = model(torch.tensor([encode("shakesp")], device=device))[0, -1].softmax(-1)
    best = decode([chances.argmax().item()])
    e = chances[encode("e")[0]].item()
    print(f"step {step:4d} | train {train:.2f} | val {val:.2f} | top guess {best!r} | e {e:.1%}")

for step in range(2001):
    if step % 200 == 0:
        report(step)
    loss = get_loss("train")
    opt.zero_grad()
    loss.backward()                                                      # 3. blame
    opt.step()                                                           # 4. improve

name = "model_rope.pt" if use_rope else "model.pt"
torch.save({"config": config, "model": model.state_dict()}, name)
print("saved", name)