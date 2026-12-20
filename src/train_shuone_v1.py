import time
import math
import torch
from model import ShuOneModel
from vocab import VOCAB_SIZE, encode, decode

device = "cuda" if torch.cuda.is_available() else "cpu"
dev_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
print(f"Pre-training ShuOneAI v1 (TinyStories) on: {dev_name}")

# 1. Load & clean TinyStories dataset
with open("data/tinystories.txt", "r", encoding="utf-8") as f:
    text = f.read().replace("\r\n", "\n")

# Clean story separators and smart unicode punctuation for ASCII vocab
text = text.replace("<|endoftext|>", "\n\n")
replacements = {
    "\u201c": '"', "\u201d": '"',
    "\u2018": "'", "\u2019": "'",
    "\u2014": "-", "\u2013": "-",
    "\u2026": "...",
}
for bad, good in replacements.items():
    text = text.replace(bad, good)

data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]
print(f"Corpus size: {len(text):,} chars | Train: {len(train_data):,} | Val: {len(val_data):,}")

# Upgraded Config (~4.8M Parameters)
config = {
    "vocab_size": VOCAB_SIZE,
    "block_size": 256,
    "n_embd": 256,
    "n_head": 8,
    "n_layer": 6,
    "dropout": 0.15,
}

batch_size = 64
max_iters = 5000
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
            with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=torch.float16):
                _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out

model = ShuOneModel(**config).to(device)
print(f"Total Parameters: {sum(p.numel() for p in model.parameters()):,}\n")

optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=0.1)
scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

best_val_loss = float("inf")
start_time = time.time()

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
            }, "brains/shuone_v1.pth")
            status = " [Saved Best Brain]"
        print(f"Step {step:4d} | Train: {losses['train']:.4f} | Val: {losses['val']:.4f} | LR: {lr:.5f} | {elapsed:.1f}s{status}")

    xb, yb = get_batch("train")
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=torch.float16):
        _, loss = model(xb, yb)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()

ckpt = torch.load("brains/shuone_v1.pth", map_location=device, weights_only=True)
model.load_state_dict(ckpt["model_state"])
model.eval()

prompt = "Once upon a time, a little robot"
context = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
output_ids = model.generate(context, max_new_tokens=300, temperature=0.7, top_k=40)[0].tolist()
print("\n--- ShuOneAI v1 (TinyStories Modern English) Output ---")
print(decode(output_ids))