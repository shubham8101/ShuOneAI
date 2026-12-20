import torch
import torch.nn as nn

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Training on:", torch.cuda.get_device_name(0))

# 1. Read training data from external file (data.txt)
with open("data/data.txt", "r", encoding="utf-8") as f:
    text = f.read().lower()

# 2. Tokenizer
chars = sorted(list(set(text)))
vocab_size = len(chars)
char_to_idx = {ch: i for i, ch in enumerate(chars)}
idx_to_char = {i: ch for i, ch in enumerate(chars)}

context_len = 8
X_list, Y_list = [], []
for i in range(len(text) - context_len):
    X_list.append([char_to_idx[c] for c in text[i : i + context_len]])
    Y_list.append(char_to_idx[text[i + context_len]])

X = torch.tensor(X_list, device=device)
Y = torch.tensor(Y_list, device=device)

# 3. Slightly bigger Neural Network for multi-sentence text
class ShuOneTinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, 32)
        self.net = nn.Sequential(
            nn.Linear(32 * context_len, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, vocab_size)
        )

    def forward(self, x):
        e = self.embed(x).view(x.shape[0], -1)
        return self.net(e)

model = ShuOneTinyLM().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
loss_fn = nn.CrossEntropyLoss()

# 4. Train for 800 steps
for step in range(800):
    logits = model(X)
    loss = loss_fn(logits, Y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 200 == 0:
        print(f"Step {step} | Loss: {loss.item():.4f}")

# Save the trained AI brain!
torch.save(model.state_dict(), "brains/shuone_brain.pth")
print("\nBrain saved to brains/shuone_brain.pth!")

# 5. Generate text with Temperature (Creativity control)
def generate(seed, length=120, temperature=0.8):
    generated = seed.lower()
    for _ in range(length):
        inp = torch.tensor([[char_to_idx[c] for c in generated[-context_len:]]], device=device)
        logits = model(inp) / temperature
        probs = torch.softmax(logits, dim=-1)
        next_idx = torch.multinomial(probs, num_samples=1).item()
        generated += idx_to_char[next_idx]
    return generated

print("\n--- Generated (temperature=0.5, Focused) ---")
print(generate("shuone a", temperature=0.5))

print("\n--- Generated (temperature=1.2, Creative) ---")
print(generate("shuone a", temperature=1.2))