import torch
from model import ShuOneModel

device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Load saved checkpoint (weights + config + vocab)
ckpt = torch.load("brains/shuone_v1.pth", map_location=device, weights_only=False)
config = ckpt["config"]
char_to_idx = ckpt["char_to_idx"]
idx_to_char = ckpt["idx_to_char"]

model = ShuOneModel(**config).to(device)
model.load_state_dict(ckpt["model_state"])
model.eval()

print(f"ShuOneAI v1 Loaded! ({sum(p.numel() for p in model.parameters()):,} params on {device.upper()})")
print("Type any starting text (or 'exit' to quit)\n")

# 2. Interactive generation loop
while True:
    prompt = input("Prompt: ")
    if prompt.strip().lower() == "exit":
        break

    if not prompt:
        context = torch.zeros((1, 1), dtype=torch.long, device=device)
    else:
        encoded = [char_to_idx.get(c, char_to_idx[" "]) for c in prompt]
        context = torch.tensor([encoded], dtype=torch.long, device=device)

    output_ids = model.generate(context, max_new_tokens=300, temperature=0.8, top_k=40)[0].tolist()
    print("\n--- ShuOneAI v1 ---")
    print("".join([idx_to_char[i] for i in output_ids]))
    print("-" * 45 + "\n")