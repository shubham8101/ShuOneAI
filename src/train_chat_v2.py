import time
import math
import random
import torch
from model import ShuOneModel
from bpe import BPETokenizer, PAD_ID, normalize

device = "cuda" if torch.cuda.is_available() else "cpu"
dev_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
print(f"Fine-Tuning ShuOneAI v2 (BPE Base) on: {dev_name}")

# 1. Load pretrained v2 base brain and matching BPE tokenizer
base_ckpt = torch.load("brains/shuone_v2.pth", map_location=device, weights_only=True)
tok_path = base_ckpt["tokenizer_path"]
tok = BPETokenizer.load(tok_path)
print(f"Loaded BPE tokenizer: {tok_path} (vocab_size={tok.vocab_size})")

# 2. Load clean Q&A pairs
with open("data/chat_data.txt", "r", encoding="utf-8") as f:
    raw_lines = [line.strip() for line in f if line.strip()]

pair_records = []
for i in range(0, len(raw_lines) - 1, 2):
    user_part = normalize(raw_lines[i].replace("user:", "", 1))
    bot_part = raw_lines[i + 1].replace("shuone:", "", 1).strip().lower()
    # Keep NO trailing space on prompt_text; BPE attaches leading space to first reply word
    prompt_text = f"user: {user_part}\nshuone:"
    reply_text = f" {bot_part}\n"
    pair_records.append((f"user: {user_part}", prompt_text, reply_text))

max_seen = max(len(tok.encode(p + r)) for _, p, r in pair_records)
MAX_LEN = max(64, max_seen)
assert MAX_LEN <= base_ckpt["config"]["block_size"], f"MAX_LEN {MAX_LEN} exceeds block_size!"

def build_tensors(records):
    X_list, Y_list = [], []
    for _, prompt_text, reply_text in records:
        p_ids = tok.encode(prompt_text)
        r_ids = tok.encode(reply_text)
        ids = (p_ids + r_ids)[: MAX_LEN + 1]
        ids += [PAD_ID] * (MAX_LEN + 1 - len(ids))
        x = ids[:-1]
        # Mask prompt tokens and PAD tokens so loss trains only on bot reply + '\n'
        y = [
            t if (i >= len(p_ids) - 1 and t != PAD_ID) else -100
            for i, t in enumerate(ids[1:])
        ]
        X_list.append(x)
        Y_list.append(y)
    return torch.tensor(X_list, dtype=torch.long), torch.tensor(Y_list, dtype=torch.long)

# 3. Leak-free split by unique user question (15% unseen phrasings in Val)
qs = sorted({q_key for q_key, _, _ in pair_records})
random.seed(42)
random.shuffle(qs)
val_qs = set(qs[: max(1, int(0.15 * len(qs)))])

train_records = [rec for rec in pair_records if rec[0] not in val_qs]
val_records = [rec for rec in pair_records if rec[0] in val_qs]

X_train, Y_train = build_tensors(train_records)
X_val, Y_val = build_tensors(val_records)

# 4. Initialize model from v2 base checkpoint
config = dict(base_ckpt["config"])
config["dropout"] = 0.2

model = ShuOneModel(**config).to(device)
model.load_state_dict(base_ckpt["model_state"])
print(f"Loaded Base Brain ({sum(p.numel() for p in model.parameters()):,} params)")
print(f"Max pair tokens: {max_seen} (MAX_LEN={MAX_LEN})")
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
                "tokenizer_path": tok_path,
            }, "brains/shuone_chat_v2.pth")
            status = " [Saved Best Brain]"
        print(f"Step {step:4d} | Train: {loss.item():.4f} | Val: {val_loss:.4f} | {time.time() - start_time:.1f}s{status}")

print(f"\nDone! Best Val Loss: {best_val_loss:.4f} saved to brains/shuone_chat_v2.pth")