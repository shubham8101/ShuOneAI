import torch
from model import ShuOneModel
from vocab import NEWLINE_ID, encode, decode, normalize

device = "cuda" if torch.cuda.is_available() else "cpu"

ckpt = torch.load("brains/shuone_chat_v1.pth", map_location=device, weights_only=True)
model = ShuOneModel(**ckpt["config"]).to(device)
model.load_state_dict(ckpt["model_state"])
model.eval()

print("ShuOneAI Modular Chat Ready! (Type 'exit' to quit)\n")

while True:
    user_msg = input("You: ").strip()
    if user_msg.lower() == "exit":
        break
    if not user_msg:
        continue

    clean_msg = normalize(user_msg)
    prompt = f"user: {clean_msg}\nshuone: "
    idx = torch.tensor([encode(prompt)], dtype=torch.long, device=device)

    out_ids = model.generate(
        idx,
        max_new_tokens=120,
        temperature=0.2,
        top_k=20,
        stop_token_id=NEWLINE_ID,
    )[0].tolist()

    reply = decode(out_ids[len(prompt):]).strip()
    print(f"ShuOneAI: {reply}\n")