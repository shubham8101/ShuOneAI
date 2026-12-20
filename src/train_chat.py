import time
import math
import random
import torch
from model import ShuOneModel
from vocab import PAD_ID, encode, normalize

device = "cuda" if torch.cuda.is_available() else "cpu"
dev_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
print(f"Fine-Tuning ShuOneAI (TinyStories Base) on: {dev_name}")

with open("data/chat_data.txt", "r", encoding="utf-8") as f:
    raw_lines = [line.strip() for line in f if line.strip()]

pairs = []
for i in range(0, len(raw_lines) - 1, 2):
    user_part = normalize(raw_lines[i].replace("user:", "", 1))
    bot_part = raw_lines[i + 1].replace("shuone:", "", 1).strip().lower()
    pairs.append(f"user: {user_part}\nshuone: {bot_part}\n")

MAX_LEN = 144

def build_tensors(pair_list):
    X_list, Y_list = [], []
    for p in pair_list:
        prompt_len = len(p.split("shuone:")[0]) + len("shuone:")
        ids = encode(p)[: MAX_LEN + 1]
        ids += [PAD_ID] * (MAX_LEN + 1 - len(ids))
        x = ids[:-1]
        y = [
            t if (i >= prompt_len - 1 and t != PAD_ID) else -100
            for i, t in enumerate(ids[1:])
        ]
        X_list.append(x)
        Y_list.append(y)
    return torch.tensor(X_list, dtype=torch.long), torch.tensor(Y_list, dtype=torch.long)

# Leak-free split by unique user question (15% unseen phrasings in Val)
qs = sorted({p.split("\n")[0] for p in pairs})
random.seed(42)
random.shuffle(qs)
val_qs = set(qs[: max(1, int(0.15 * len(qs)))])

train_pairs = [p for p in pairs if p.split("\n")[0] not in val_qs]
val_pairs = [p for p in pairs if p.split("\n")[0] in val_qs]

X_train, Y_train = build_tensors(train_pairs)
X_val, Y_val = build_tensors(val_pairs)

# Load Pretrained 4.8M TinyStories Base Model
base_ckpt = torch.load("brains/shuone_v1.pth", map_location=device, weights_only=True)
config = base_ckpt["config"]
config["dropout"] = 0.2

model = ShuOneModel(**config).to(device)
model.load_state_dict(base_ckpt["model_state"])
print(f"Loaded Base Brain ({sum(p.numel() for p in model.parameters()):,} params)")
print(f"Train: {len(X_train)} pairs ({len(qs) - len(val_qs)} qs) | Val: {len(X_val)} pairs ({len(val_qs)} unseen qs)\n")

batch_size = 32
max_iters = 1200
eval_interval = 100
max_lr = 2e-4
min_lr = 2e-5

def get_batch():
    ix = torch.randint(len(X_train), (batch_size,))
    return X_train[ix].to(device), Y_train[ix].to(device)

def get_lr(step):
    decay = step / max_iters
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * decay)) * (max_lr - min_lr)

@torch.no_grad()
def estimate_val_loss():
    model.eval()
    total_loss, batches = 0.0, 0
    for start in range(0, len(X_val), batch_size):
        xb = X_val[start : start + batch_size].to(device)
        yb = Y_val[start : start + batch_size].to(device)
        _, loss = model(xb, yb)
        total_loss += loss.item()
        batches += 1
    model.train()
    return total_loss / max(1, batches)

optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=0.1)
best_val_loss = float("inf")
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

    if step % eval_interval == 0:
        val_loss = estimate_val_loss()
        status = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "model_state": model.state_dict(),
                "config": config,
            }, "brains/shuone_chat_v1.pth")
            status = " [Saved Best Brain]"
        print(f"Step {step:4d} | Train: {loss.item():.4f} | Val: {val_loss:.4f} | {time.time() - start_time:.1f}s{status}")

print(f"\nDone! Best Val Loss: {best_val_loss:.4f} saved to brains/shuone_chat_v1.pth")