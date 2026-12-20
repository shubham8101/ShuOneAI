import torch
import torch.nn as nn

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Training on:", torch.cuda.get_device_name(0))

# 1. Text Data (AI will learn to write this from scratch!)
text = "shuone ai is building india's own ai from scratch. "

# 2. Tokenizer: Convert every unique character to a number (0, 1, 2...)
chars = sorted(list(set(text)))
vocab_size = len(chars)
char_to_idx = {ch: i for i, ch in enumerate(chars)}
idx_to_char = {i: ch for i, ch in enumerate(chars)}

# Prepare training pairs: given 3 characters -> predict the 4th character
context_len = 6
X_list, Y_list = [], []
for i in range(len(text) - context_len):
    X_list.append([char_to_idx[c] for c in text[i : i + context_len]])
    Y_list.append(char_to_idx[text[i + context_len]])

X = torch.tensor(X_list, device=device)
Y = torch.tensor(Y_list, device=device)

# 3. Tiny Text AI Model (Embedding + Linear layers)
class TinyTextAI(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, 16)
        self.net = nn.Sequential(
            nn.Linear(16 * context_len, 64),
            nn.ReLU(),
            nn.Linear(64, vocab_size)
        )

    def forward(self, x):
        e = self.embed(x).view(x.shape[0], -1)
        return self.net(e)

model = TinyTextAI().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

# 4. Train for 500 steps
for step in range(500):
    logits = model(X)
    loss = loss_fn(logits, Y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 100 == 0:
        print(f"Step {step} | Loss: {loss.item():.4f}")

# 5. Generate new text starting from just "shu"
seed = "shuone"
generated = seed
for _ in range(47):
    inp = torch.tensor([[char_to_idx[c] for c in generated[-context_len:]]], device=device)
    logits = model(inp)
    next_idx = torch.argmax(logits, dim=1).item()
    generated += idx_to_char[next_idx]

print("\nAI Generated Text:")
print(generated)