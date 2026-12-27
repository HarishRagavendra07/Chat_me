import torch
from data import encode, decode
from model import GPT

saved = torch.load("model.pt", map_location="cpu")
model = GPT(**saved["config"])
model.load_state_dict(saved["model"])
model.eval()
block_size = saved["config"]["block_size"]

@torch.no_grad()
def generate(text, n):
    ids = encode(text)
    for _ in range(n):
        x = torch.tensor([ids[-block_size:]])                  # last 64 letters at most
        chances = (model(x)[0, -1]/0.5).softmax(-1)                  # 65 chances
        ids.append(torch.multinomial(chances, 1).item())       # pick one, add it
    return decode(ids)

if __name__ == "__main__":
    print(generate(input("Start with: "), 500))