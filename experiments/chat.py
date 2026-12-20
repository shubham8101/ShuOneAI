import torch
import torch.nn as nn

device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Load vocabulary from data.txt (must match training)
with open("data/data.txt", "r", encoding="utf-8") as f:
    text = f.read().lower()

chars = sorted(list(set(text)))
vocab_size = len(chars)
char_to_idx = {ch: i for i, ch in enumerate(chars)}
idx_to_char = {i: ch for i, ch in enumerate(chars)}
context_len = 8

# 2. Same model structure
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

# 3. Load the saved brain (NO training needed!)
model = ShuOneTinyLM().to(device)
model.load_state_dict(torch.load("brains/shuone_brain.pth", map_location=device, weights_only=True))
model.eval()
print("ShuOneAI Brain Loaded! (Type 'exit' to quit)\n")

# 4. Generate text function
def generate(seed, length=120, temperature=0.8):
    generated = seed.lower()
    padded = generated.rjust(context_len)
    for _ in range(length):
        window = padded[-context_len:]
        inp = torch.tensor([[char_to_idx.get(c, char_to_idx[" "]) for c in window]], device=device)
        with torch.no_grad():
            logits = model(inp) / temperature
            probs = torch.softmax(logits, dim=-1)
            next_idx = torch.multinomial(probs, num_samples=1).item()
        next_char = idx_to_char[next_idx]
        generated += next_char
        padded += next_char
    return generated

# 5. Interactive loop
while True:
    prompt = input("You (starting words): ")
    if prompt.lower() == "exit":
        break
    print("\nShuOneAI:")
    print(generate(prompt))
    print("-" * 40)