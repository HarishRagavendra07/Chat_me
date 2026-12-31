import torch

def rope(x, start=0):                                         # start: position of the first letter
    T, C = x.shape[-2:]
    speeds = 1.0 / 10000 ** (torch.arange(0, C, 2, device=x.device) / C)
    angles = torch.arange(start, start + T, device=x.device)[:, None] * speeds   # position x speed
    cos, sin = angles.cos(), angles.sin()
    a, b = x[..., 0::2], x[..., 1::2]                         # split the numbers into pairs
    return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2)

if __name__ == "__main__":
    torch.manual_seed(0)
    q, k = torch.randn(8), torch.randn(8)
    Q, K = rope(q.expand(12, 8)), rope(k.expand(12, 8))       # same letter at 12 positions

    print("length before and after:", round(q.norm().item(), 3), round(Q[5].norm().item(), 3))
    print("position 3 looks at 1:", round((Q[3] @ K[1]).item(), 3))
    print("position 9 looks at 7:", round((Q[9] @ K[7]).item(), 3))
    print("position 9 looks at 1:", round((Q[9] @ K[1]).item(), 3))
