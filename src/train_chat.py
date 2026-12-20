import time
import math
import torch
from model import ShuOneModel

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Training Fixed SFT ShuOneAI Chat Brain on:", torch.cuda.get_device_name(0))

with open("data/chat_data.txt", "r", encoding="utf-8") as f:
    raw_lines = [line.strip().lower() for line in f if line.strip()]

# Pair up every (user, shuone) conversation cleanly
pairs = []
for i in range(0, len(raw_lines) - 1, 2):
    pairs.append(raw_lines[i] + "\n" + raw_lines[i + 1] + "\n")

full_text = "".join(pairs)
chars = sorted(list(set(full_text)))
pad_char = "\0"
if pad_char not in chars:
    chars.insert(0, pad_char)

vocab_size = len(chars)
char_to_idx = {ch: i for i, ch in enumerate(chars)}
idx_to_char = {i: ch for i, ch in enumerate(chars)}
pad_id = char_to_idx[pad_char]

# Encode every Q&A pair starting at position 0 (padded to block_size + 1)
block_size = 128
encoded_pairs = []
for p in pairs:
    ids = [char_to_idx[c] for c in p][: block_size + 1]
    ids += [pad_id] * (block_size + 1 - len(ids))
    encoded_pairs.append(ids)

pair_tensor = torch.tensor(encoded_pairs, dtype=torch.long, device=device)

config = {
    "vocab_size": vocab_size,
    "block_size": block_size,
    "n_embd": 128,
    "n_head": 4,
    "n_layer": 4,
    "dropout": 0.1,
}

batch_size = 32
max_iters = 2000
max_lr = 1e-3
min_lr = 1e-4

def get_batch():
    ix = torch.randint(len(pair_tensor), (batch_size,))
    batch = pair_tensor[ix]
    return batch[:, :-1], batch[:, 1:]

def get_lr(step):
    decay = step / max_iters
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * decay)) * (max_lr - min_lr)

model = ShuOneModel(**config).to(device)
print(f"Pairs: {len(pairs)} | Parameters: {sum(p.numel() for p in model.parameters()):,}\n")

optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=0.05)
start_time = time.time()

for step in range(max_iters + 1):
    lr = get_lr(step)
    for pg in optimizer.param_groups:
        pg["lr"] = lr

    xb, yb = get_batch()
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if step % 400 == 0:
        print(f"Step {step:4d} | Loss: {loss.item():.4f} | LR: {lr:.5f} | {time.time() - start_time:.1f}s")

torch.save({
    "model_state": model.state_dict(),
    "config": config,
    "char_to_idx": char_to_idx,
    "idx_to_char": idx_to_char,
}, "brains/shuone_chat_v1.pth")
print("\nFixed SFT Chat Brain saved to brains/shuone_chat_v1.pth!")