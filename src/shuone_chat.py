import torch
from model import ShuOneModel

device = "cuda" if torch.cuda.is_available() else "cpu"

ckpt = torch.load("brains/shuone_chat_v1.pth", map_location=device, weights_only=False)
config = ckpt["config"]
char_to_idx = ckpt["char_to_idx"]
idx_to_char = ckpt["idx_to_char"]

model = ShuOneModel(**config).to(device)
model.load_state_dict(ckpt["model_state"])
model.eval()

print("ShuOneAI Modular Chat Ready! (Type 'exit' to quit)\n")

while True:
    user_msg = input("You: ").strip()
    if user_msg.lower() == "exit":
        break
    if not user_msg:
        continue

    clean_msg = " ".join(user_msg.lower().split()).rstrip("?!. ")
    prompt = f"user: {clean_msg}\nshuone: "
    encoded = [char_to_idx.get(c, char_to_idx[" "]) for c in prompt]
    idx = torch.tensor([encoded], dtype=torch.long, device=device)

    out_ids = model.generate(idx, max_new_tokens=120, temperature=0.2, top_k=20)[0].tolist()
    full_text = "".join([idx_to_char[i] for i in out_ids])
    reply = full_text[len(prompt):].split("\n")[0]
    print(f"ShuOneAI: {reply}\n")