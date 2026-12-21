import torch
from model import ShuOneModel
from bpe import BPETokenizer, NEWLINE_ID, PAD_ID, normalize

device = "cuda" if torch.cuda.is_available() else "cpu"

ckpt = torch.load("brains/shuone_chat_v2.pth", map_location=device, weights_only=True)
config = ckpt["config"]
tok = BPETokenizer.load(ckpt["tokenizer_path"])

model = ShuOneModel(**config).to(device)
model.load_state_dict(ckpt["model_state"])
model.eval()

print("ShuOneAI v2 (BPE) Chat Ready! (Type 'exit' to quit)\n")

max_new_tokens = 64
max_prompt_tokens = config["block_size"] - max_new_tokens

while True:
    user_msg = input("You: ").strip()
    if user_msg.lower() == "exit":
        break
    clean_msg = normalize(user_msg)
    if not clean_msg:
        continue

    # Keep NO trailing space after 'shuone:' to match train_chat_v2.py BPE boundaries
    prompt = f"user: {clean_msg}\nshuone:"
    prompt_ids = tok.encode(prompt)[-max_prompt_tokens:]
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    with torch.no_grad():
        out_ids = model.generate(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=0.35,
            top_k=10,
            stop_token_id=NEWLINE_ID,
        )[0].tolist()

    reply_ids = []
    for tid in out_ids[len(prompt_ids):]:
        if tid == NEWLINE_ID or tid == PAD_ID:
            break
        reply_ids.append(tid)

    reply = tok.decode(reply_ids).strip()
    print(f"ShuOneAI: {reply}\n")