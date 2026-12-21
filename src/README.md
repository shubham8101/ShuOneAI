# ShuOneAI

A custom decoder-only Transformer language model built and trained **from scratch in PyTorch** — zero pretrained weights, zero external model APIs, and zero Hugging Face libraries.

## Highlights
- **Architecture (`src/model.py`):** 4,823,552-parameter GPT-style decoder-only Transformer (`n_embd=256`, `n_head=8`, `n_layer=6`, `block_size=256`) using `F.scaled_dot_product_attention(is_causal=True)`, GELU, weight tying (`lm_head` shares `token_embedding`), and GPT-2-style scaled initialization.
- **Shared Fixed Vocabulary (`src/vocab.py`):** 98 printable ASCII characters (`\0` reserved as `PAD_ID`, `\n` as `NEWLINE_ID`) plus a shared `normalize()` helper so pretraining, fine-tuning, and inference always align.
- **2-Stage Training Pipeline:**
  1. **Pretraining (`src/train_shuone_v1.py`):** Trains the base brain (`brains/shuone_v1.pth`) on modern English text (`TinyStoriesV2-GPT4-valid.txt`, downloaded locally to `data/tinystories.txt` and gitignored) using AdamW, cosine LR decay (`6e-4 → 6e-5`), and FP16 mixed precision.
  2. **Supervised Fine-Tuning (`src/train_chat.py`):** Loads `brains/shuone_v1.pth` and fine-tunes on clean single-topic Q&A pairs with `ignore_index=-100` loss masking (user prompts and `\0` padding ignored), a leak-free question-level 85/15 train/val split, and best-val checkpointing.

## Data Transparency
- **Pretraining corpus:** `TinyStoriesV2-GPT4-valid.txt` (~22.5 MB, GPT-4-generated synthetic short stories; used purely as plain `.txt` to teach modern English grammar — zero pretrained weights, external APIs, or Hugging Face libraries are used).
- **Fine-tuning dataset (`src/build_chat_data.py`):** 73 strictly single-topic hand-written intent templates expanded to **1,528 clean Q&A pairs** (392 unique prompts, max length 131 chars inside `MAX_LEN=144`). Every reply accurately matches every prompt in its intent group.

## v1 Results (NVIDIA GeForce RTX 3050 Laptop GPU)
- **Chat SFT (`brains/shuone_chat_v1.pth`):** 1,306 train pairs / 222 val pairs (unseen question phrasings), `max_iters=1200`, `batch_size=32`, `lr=2e-4 → 2e-5`, finished in **79.1s**.
- **Best Checkpoint:** Train Loss `0.1067` | Val Loss `0.0602` *(val runs with dropout disabled and uses teacher forcing over paraphrased replies shared with train intents).*

## Project Structure
```text
ShuOneAI/
├── brains/
│   ├── old/                # Early experiment checkpoints (gitignored)
│   ├── shuone_v1.pth       # 4.8M pretrained base brain (gitignored)
│   └── shuone_chat_v1.pth  # Fine-tuned chat brain (gitignored)
├── data/
│   ├── chat_data.txt       # Generated SFT dataset
│   ├── shakespeare.txt     # Initial benchmark corpus
│   └── tinystories.txt     # Pretraining corpus (gitignored)
├── experiments/            # Early prototypes (first_ai.py .. sixth_ai.py, chat.py)
├── src/
│   ├── build_chat_data.py  # Generates clean 73-intent Q&A dataset
│   ├── generate_v1.py      # Base-brain text completion
│   ├── model.py            # ShuOneModel Transformer definition
│   ├── shuone_chat.py      # Interactive chat CLI (stop at '\n', temp=0.35, top_k=6)
│   ├── train_chat.py       # Leak-free SFT fine-tuning script
│   ├── train_shuone_v1.py  # Pretraining script
│   └── vocab.py            # Shared 98-char ASCII vocab & normalize()
├── .gitignore
├── README.md
└── requirements.txt
```

## Quickstart
```bash
pip install -r requirements.txt

# 1. Download plain .txt pretraining corpus to data/tinystories.txt
# (Plain text file only — zero Hugging Face libraries or pretrained models used)
curl.exe -L -o data/tinystories.txt "[https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt](https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt)"

# 2. Generate clean chat dataset
python src/build_chat_data.py

# 3. Pretrain base brain & fine-tune chat brain
python src/train_shuone_v1.py
python src/train_chat.py

# 4. Chat locally
python src/shuone_chat.py
```
*(Model checkpoints `*.pth` are gitignored — back up `brains/` locally or on Google Drive.)*

## Roadmap (v2)
- [ ] Pure-Python byte-level BPE tokenizer (`src/bpe.py`) trained from scratch
- [ ] Subword-level base pretraining & SFT fine-tuning
- [ ] Unknown-topic fallback handling + optional multi-turn chat history
- [ ] Optional transition to a 100% human-written pretraining corpus after v2 verification