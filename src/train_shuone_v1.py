import time
import math
import torch
from model import ShuOneModel

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Training Upgraded ShuOneAI v1 on:", torch.cuda.get_device_name(0))

# 1. Load dataset
with open("data/shakespeare.txt", "r", encoding="utf-8") as f:
    text = f.read()

chars = sorted(list(set(text)))
vocab_size = len(chars)
char_to_idx = {ch: i for i, ch in enumerate(chars)}
idx_to_char = {i: ch for i, ch in enumerate(chars)}

data = torch.tensor([char_to_idx[c] for c in text], dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]

# Upgraded Config (~3.2M Parameters)
config = {
    "vocab_size": vocab_size,
    "block_size": 256,
    "n_embd": 256,
    "n_head": 8,
    "n_layer": 6,
    "dropout": 0.2,
}

batch_size = 64
max_iters = 4000
eval_interval = 500
max_lr = 6e-4
min_lr = 6e-5
warmup_iters = 200

def get_batch(split):
    src = train_data if split == "train" else val_data
    ix = torch.randint(len(src) - config["block_size"], (batch_size,))
    x = torch.stack([src[i : i + config["block_size"]] for i in ix]).to(device)
    y = torch.stack([src[i + 1 : i + config["block_size"] + 1] for i in ix]).to(device)
    return x, y

def get_lr(step):
    if step < warmup_iters:
        return max_lr * (step + 1) / warmup_iters
    decay_ratio = (step - warmup_iters) / (max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)

@torch.no_grad()
def estimate_loss(model):
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(40)
        for k in range(40):
            X, Y = get_batch(split)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

model = ShuOneModel(**config).to(device)
print(f"Total Parameters: {sum(p.numel() for p in model.parameters()):,}\n")

optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=0.1)
scaler = torch.amp.GradScaler("cuda")

best_val_loss = float("inf")
start_time = time.time()

# 2. Training Loop
for step in range(max_iters + 1):
    lr = get_lr(step)
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr

    if step % eval_interval == 0:
        losses = estimate_loss(model)
        elapsed = time.time() - start_time
        status = ""
        if losses["val"] < best_val_loss:
            best_val_loss = losses["val"]
            torch.save({
                "model_state": model.state_dict(),
                "config": config,
                "char_to_idx": char_to_idx,
                "idx_to_char": idx_to_char,
            }, "brains/shuone_v1.pth")
            status = " [Saved Best Brain]"
        print(f"Step {step:4d} | Train: {losses['train']:.4f} | Val: {losses['val']:.4f} | LR: {lr:.5f} | {elapsed:.1f}s{status}")

    xb, yb = get_batch("train")
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        _, loss = model(xb, yb)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()

# 3. Generate with the Best Saved Brain
ckpt = torch.load("brains/shuone_v1.pth", map_location=device, weights_only=False)
model.load_state_dict(ckpt["model_state"])
model.eval()

context = torch.zeros((1, 1), dtype=torch.long, device=device)
output_ids = model.generate(context, max_new_tokens=400, temperature=0.8, top_k=40)[0].tolist()
print("\n--- Upgraded ShuOneAI v1 (3.2M Params) Output ---")
print("".join([idx_to_char[i] for i in output_ids]))