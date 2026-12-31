"""Check that the KV cache changes the speed, not the answers."""
import torch
from data import val_data
from model import GPT

@torch.no_grad()
def biggest_difference(path):
    saved = torch.load(path, map_location="cpu")
    model = GPT(**saved["config"])
    model.load_state_dict(saved["model"])
    model.eval()

    ids = val_data[:64][None]                        # 64 letters the model never trained on
    full = model(ids)                                # all 64 at once, no cache

    cache = model.new_cache()
    parts = [model(ids[:, :10], cache)]              # prefill: the first 10 letters together
    for t in range(10, 64):
        parts.append(model(ids[:, t:t + 1], cache))  # decode: one letter at a time
    return (full - torch.cat(parts, dim=1)).abs().max().item()

if __name__ == "__main__":
    for path in ("model.pt", "model_rope.pt"):
        diff = biggest_difference(path)
        print(f"{path:<15} biggest score difference: {diff:.1e}  {'same answers' if diff < 1e-3 else 'DIFFERENT!'}")
        assert diff < 1e-3
