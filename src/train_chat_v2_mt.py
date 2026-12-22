import time
import math
import random
import torch
from model import ShuOneModel
from bpe import BPETokenizer, PAD_ID, normalize

device = "cuda" if torch.cuda.is_available() else "cpu"
dev_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
print(f"Fine-Tuning ShuOneAI v2 Multi-Turn Memory (Balanced) on: {dev_name}")

# 1. Load pretrained v2 base brain and matching BPE tokenizer
base_ckpt = torch.load("brains/shuone_v2.pth", map_location=device, weights_only=True)
tok_path = base_ckpt["tokenizer_path"]
tok = BPETokenizer.load(tok_path)
print(f"Loaded BPE tokenizer: {tok_path} (vocab_size={tok.vocab_size})")

# 2. Load multi-turn + single-turn conversations separated by blank lines
with open("data/chat_data_mt.txt", "r", encoding="utf-8") as f:
    raw = f.read().replace("\r\n", "\n")

raw_blocks = [b.strip() for b in raw.strip().split("\n\n") if b.strip()]

conversations = []
for block in raw_blocks:
    lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
    if len(lines) < 2 or len(lines) % 2 != 0:
        continue
    turns = []
    valid = True
    for i in range(0, len(lines), 2):
        if not lines[i].startswith("user:") or not lines[i + 1].startswith("shuone:"):
            valid = False
            break
        u = normalize(lines[i].replace("user:", "", 1))
        a = lines[i + 1].replace("shuone:", "", 1).strip().lower()
        turns.append((u, a))
    if valid and turns:
        conversations.append(turns)

def encode_conversation(turns):
    """Encodes all turns while keeping prompt/reply BPE boundaries exact."""
    ids = []
    is_reply = []
    for u, a in turns:
        # Keep NO trailing space on prompt; BPE attaches leading space to first reply word
        p_ids = tok.encode(f"user: {u}\nshuone:")
        r_ids = tok.encode(f" {a}\n")
        ids.extend(p_ids)
        is_reply.extend([False] * len(p_ids))
        ids.extend(r_ids)
        is_reply.extend([True] * len(r_ids))
    return ids, is_reply

# 3. Leak-free split BEFORE stitching random topic-switching multi-turn chats
rng = random.Random(42)

single_convos = [c for c in conversations if len(c) == 1]
multi_convos = [c for c in conversations if len(c) > 1]

single_qs = sorted({c[0][0] for c in single_convos})
rng.shuffle(single_qs)
val_single_qs = set(single_qs[: max(1, int(0.15 * len(single_qs)))])

multi_keys = sorted({tuple(c) for c in multi_convos})
rng.shuffle(multi_keys)
val_multi_keys = set(multi_keys[: max(1, int(0.15 * len(multi_keys)))])

train_single = [c for c in single_convos if c[0][0] not in val_single_qs]
val_single = [c for c in single_convos if c[0][0] in val_single_qs]

train_multi = [c for c in multi_convos if tuple(c) not in val_multi_keys]
val_multi = [c for c in multi_convos if tuple(c) in val_multi_keys]

enc_train_single = [(c, *encode_conversation(c)) for c in train_single]
enc_val_single = [(c, *encode_conversation(c)) for c in val_single]
enc_train_multi = [(c, *encode_conversation(c)) for c in train_multi]
enc_val_multi = [(c, *encode_conversation(c)) for c in val_multi]

MAX_LEN = 160
assert MAX_LEN <= base_ckpt["config"]["block_size"]

def stitch_random_convos(pool, count, n_turns, max_tokens):
    """Chains independent Q&As strictly from the SAME split (zero leakage)
    so every intent learns to work at Turn 2 and Turn 3, not only Turn 1."""
    stitched = []
    attempts = 0
    limit = count * 10
    while len(stitched) < count and attempts < limit:
        attempts += 1
        picks = rng.sample(pool, n_turns)
        if len({p[0][0][0] for p in picks}) < n_turns:
            continue
        ids = []
        is_reply = []
        turns = []
        for c, c_ids, c_rep in picks:
            turns.extend(c)
            ids.extend(c_ids)
            is_reply.extend(c_rep)
        if len(ids) <= max_tokens:
            stitched.append((turns, ids, is_reply))
    return stitched

# Build topic-switching 2-turn & 3-turn conversations strictly within Train and within Val
train_switch_2 = stitch_random_convos(enc_train_single, count=1200, n_turns=2, max_tokens=MAX_LEN)
train_switch_3 = stitch_random_convos(enc_train_single, count=1200, n_turns=3, max_tokens=MAX_LEN)
val_switch = (
    stitch_random_convos(enc_val_single, count=80, n_turns=2, max_tokens=MAX_LEN)
    + stitch_random_convos(enc_val_single, count=80, n_turns=3, max_tokens=MAX_LEN)
)

# Upsample memory/follow-up dialogues x2 in Train ONLY so they stay ~15% of batches
train_items = enc_train_single + train_switch_2 + train_switch_3 + enc_train_multi * 2
rng.shuffle(train_items)

val_items = enc_val_single + val_switch + enc_val_multi

max_seen = max(len(ids) for _, ids, _ in train_items + val_items)
assert max_seen <= MAX_LEN, f"Found convo with {max_seen} tokens > MAX_LEN={MAX_LEN}"

def build_tensors(items):
    X_list, Y_list = [], []
    for _, ids, is_reply in items:
        pad_n = MAX_LEN + 1 - len(ids)
        ids_p = ids + [PAD_ID] * pad_n
        rep_p = is_reply + [False] * pad_n
        x = ids_p[:-1]
        # Compute loss on EVERY shuone reply token (including '\n'); mask all prompts & PAD
        y = [t if (flag and t != PAD_ID) else -100 for t, flag in zip(ids_p[1:], rep_p[1:])]
        X_list.append(x)
        Y_list.append(y)
    return torch.tensor(X_list, dtype=torch.long), torch.tensor(Y_list, dtype=torch.long)

X_train, Y_train = build_tensors(train_items)
X_val, Y_val = build_tensors(val_items)
X_val_sw, Y_val_sw = build_tensors(val_switch)
X_val_mt, Y_val_mt = build_tensors(enc_val_multi)

# 4. Initialize from v2 base checkpoint
config = dict(base_ckpt["config"])
config["dropout"] = 0.2

model = ShuOneModel(**config).to(device)
model.load_state_dict(base_ckpt["model_state"])
print(f"Loaded Base Brain ({sum(p.numel() for p in model.parameters()):,} params)")
print(f"Max convo tokens: {max_seen} (MAX_LEN={MAX_LEN}, block_size={config['block_size']})")
print(
    f"Train: {len(X_train)} "
    f"(single={len(enc_train_single)}, switch2={len(train_switch_2)}, "
    f"switch3={len(train_switch_3)}, memory_x2={len(enc_train_multi) * 2})"
)
print(
    f"Val:   {len(X_val)} "
    f"(single={len(enc_val_single)}, switch={len(val_switch)}, memory={len(enc_val_multi)})\n"
)

batch_size = 32
max_iters = 2000
eval_interval = 200
max_lr = 2e-4
min_lr = 2e-5

def get_batch():
    ix = torch.randint(len(X_train), (batch_size,))
    return X_train[ix].to(device), Y_train[ix].to(device)

def get_lr(step):
    decay = step / max_iters
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * decay)) * (max_lr - min_lr)

@torch.no_grad()
def eval_loss_on(X, Y):
    model.eval()
    total_loss, batches = 0.0, 0
    for start in range(0, len(X), batch_size):
        xb = X[start : start + batch_size].to(device)
        yb = Y[start : start + batch_size].to(device)
        with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=torch.float16):
            _, loss = model(xb, yb)
        total_loss += loss.item()
        batches += 1
    model.train()
    return total_loss / max(1, batches)

optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=0.1)
scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

best_val_loss = float("inf")
start_time = time.time()

for step in range(max_iters + 1):
    lr = get_lr(step)
    for pg in optimizer.param_groups:
        pg["lr"] = lr

    xb, yb = get_batch()
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", enabled=(device == "cuda"), dtype=torch.float16):
        _, loss = model(xb, yb)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()

    if step % eval_interval == 0:
        val_loss = eval_loss_on(X_val, Y_val)
        val_sw_loss = eval_loss_on(X_val_sw, Y_val_sw)
        val_mt_loss = eval_loss_on(X_val_mt, Y_val_mt)
        status = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "model_state": model.state_dict(),
                "config": config,
                "tokenizer_path": tok_path,
            }, "brains/shuone_chat_v2_mt.pth")
            status = " [Saved Best Brain]"
        print(
            f"Step {step:4d} | Train: {loss.item():.4f} | Val: {val_loss:.4f} "
            f"| Val-Switch: {val_sw_loss:.4f} | Val-Mem: {val_mt_loss:.4f} "
            f"| {time.time() - start_time:.1f}s{status}"
        )

print(f"\nDone! Best Val Loss: {best_val_loss:.4f} saved to brains/shuone_chat_v2_mt.pth")