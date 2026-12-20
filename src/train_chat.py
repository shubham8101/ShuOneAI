import torch
from model import ShuOneModel

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Training Modular ShuOneAI Chat on:", torch.cuda.get_device_name(0))

with open("data/chat_data.txt", "r", encoding="utf-8") as f:
    text = f.read().lower()

chars = sorted(list(set(text)))
vocab_size = len(chars)
char_to_idx = {ch: i for i, ch in enumerate(chars)}
idx_to_char = {i: ch for i, ch in enumerate(chars)}

data = torch.tensor([char_to_idx[c] for c in text], dtype=torch.long, device=device)

config = {
    "vocab_size": vocab_size,
    "block_size": 64,
    "n_embd": 64,
    "n_head": 4,
    "n_layer": 3,
    "dropout": 0.1,
}

batch_size = 32
max_iters = 2000
lr = 3e-3

def get_batch():
    ix = torch.randint(len(data) - config["block_size"], (batch_size,))
    x = torch.stack([data[i : i + config["block_size"]] for i in ix])
    y = torch.stack([data[i + 1 : i + config["block_size"] + 1] for i in ix])
    return x, y

model = ShuOneModel(**config).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

for step in range(max_iters + 1):
    xb, yb = get_batch()
    _, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    if step % 500 == 0:
        print(f"Step {step:4d} | Loss: {loss.item():.4f}")

torch.save({
    "model_state": model.state_dict(),
    "config": config,
    "char_to_idx": char_to_idx,
    "idx_to_char": idx_to_char,
}, "brains/shuone_chat_v1.pth")
print("\nSaved clean chat brain to brains/shuone_chat_v1.pth!")