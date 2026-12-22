import torch
from model import ShuOneModel
from bpe import BPETokenizer, NEWLINE_ID, PAD_ID, normalize

device = "cuda" if torch.cuda.is_available() else "cpu"

ckpt = torch.load("brains/shuone_chat_v2_mt.pth", map_location=device, weights_only=True)
config = ckpt["config"]
tok = BPETokenizer.load(ckpt["tokenizer_path"])

model = ShuOneModel(**config).to(device)
model.load_state_dict(ckpt["model_state"])
model.eval()

print("ShuOneAI v2 (Multi-Turn Memory) Ready!")
print("Commands: '/reset' to clear memory, 'exit' to quit\n")

max_new_tokens = 64
max_prompt_tokens = config["block_size"] - max_new_tokens
max_history_turns = 3  # keeps up to 3 past completed turns (~3-4 turn context window)

history = []  # list of (clean_user, clean_reply)

def build_prompt(turns, current_user):
    parts = [f"user: {u}\nshuone: {a}\n" for u, a in turns]
    # Keep NO trailing space after 'shuone:' to match train_chat_v2_mt.py BPE boundaries
    parts.append(f"user: {current_user}\nshuone:")
    return "".join(parts)

while True:
    user_msg = input("You: ").strip()
    cmd = user_msg.lower()
    if cmd == "exit":
        break
    if cmd == "/reset":
        history.clear()
        print("[Memory cleared]\n")
        continue

    clean_msg = normalize(user_msg)
    if not clean_msg:
        continue

    # Keep only the most recent whole turns that fit safely in the prompt budget
    active_history = history[-max_history_turns:]
    prompt = build_prompt(active_history, clean_msg)
    prompt_ids = tok.encode(prompt)
    while len(prompt_ids) > max_prompt_tokens and active_history:
        active_history.pop(0)
        prompt = build_prompt(active_history, clean_msg)
        prompt_ids = tok.encode(prompt)

    # Fallback if a single user message alone exceeds max_prompt_tokens
    if len(prompt_ids) > max_prompt_tokens:
        prompt_ids = prompt_ids[-max_prompt_tokens:]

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

    if reply:
        history.append((clean_msg, reply.lower()))