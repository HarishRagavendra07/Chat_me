import torch
from data import encode, decode
from model import GPT

saved = torch.load("model.pt", map_location="cpu")
model = GPT(**saved["config"])
model.load_state_dict(saved["model"])
model.eval()
block_size = saved["config"]["block_size"]

@torch.no_grad()
def generate(text, n, temperature=0.5):
    ids = encode(text)
    cache, used = model.new_cache(), 0
    new = ids[-block_size:]                                    # first time: the whole prompt (prefill)
    for _ in range(n):
        if used + len(new) > block_size:                       # cache is full: restart from recent letters
            cache, used = model.new_cache(), 0
            new = ids[-(block_size // 2):]
        scores = model(torch.tensor([new]), cache)[0, -1]
        used += len(new)
        chances = (scores / temperature).softmax(-1)           # 65 chances
        ids.append(torch.multinomial(chances, 1).item())       # pick one, add it
        new = ids[-1:]                                         # next time: only the new letter (decode)
    return decode(ids)

if __name__ == "__main__":
    print(generate(input("Start with: "), 500))
