import torch

# 1. Load the raw text
with open("data/input.txt", encoding="utf-8") as f:
    text = f.read()

# 2. Tokenizer: give every unique character an ID
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}   # string -> integer
itos = {i: ch for i, ch in enumerate(chars)}   # integer -> string

def encode(s): return [stoi[c] for c in s]
def decode(ids): return "".join(itos[i] for i in ids)

# 3. Split: 90% to learn from, 10% held back to test on
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]

# 4. Pick random chunks of text
def get_batch(split, batch_size, block_size):
    d = train_data if split == "train" else val_data
    starts = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i : i + block_size] for i in starts])
    y = torch.stack([d[i + 1 : i + block_size + 1] for i in starts])
    return x, y

if __name__ == "__main__":
    print("characters:", len(text), "| vocab size:", vocab_size)
    print("encode('hello'):", encode("hello"))
    print("decoded back:", decode(encode("hello")))
    x, y = get_batch("train", batch_size=2, block_size=5)
    print("x shape:", x.shape)
    print("input :", repr(decode(x[0].tolist())))
    print("target:", repr(decode(y[0].tolist())))
