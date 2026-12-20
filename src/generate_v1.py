import torch
from model import ShuOneModel
from vocab import NEWLINE_ID, encode, decode

device = "cuda" if torch.cuda.is_available() else "cpu"

ckpt = torch.load("brains/shuone_v1.pth", map_location=device, weights_only=True)
model = ShuOneModel(**ckpt["config"]).to(device)
model.load_state_dict(ckpt["model_state"])
model.eval()

print(f"ShuOneAI v1 Loaded! ({sum(p.numel() for p in model.parameters()):,} params on {device.upper()})")
print("Type any starting text (or 'exit' to quit)\n")

while True:
    prompt = input("Prompt: ")
    if prompt.strip().lower() == "exit":
        break

    if not prompt:
        context = torch.tensor([[NEWLINE_ID]], dtype=torch.long, device=device)
    else:
        context = torch.tensor([encode(prompt)], dtype=torch.long, device=device)

    output_ids = model.generate(context, max_new_tokens=300, temperature=0.8, top_k=40)[0].tolist()
    print("\n--- ShuOneAI v1 ---")
    print(decode(output_ids))
    print("-" * 45 + "\n")