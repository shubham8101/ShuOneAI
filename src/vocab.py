import string

# Fixed shared vocabulary for both pretraining and chat fine-tuning
# Index 0 is reserved for padding ('\0')
CHARS = ["\0", "\n", "\t"] + [c for c in string.printable if c not in ("\n", "\t", "\r", "\x0b", "\x0c")]

VOCAB_SIZE = len(CHARS)
CHAR_TO_IDX = {ch: i for i, ch in enumerate(CHARS)}
IDX_TO_CHAR = {i: ch for i, ch in enumerate(CHARS)}
PAD_ID = CHAR_TO_IDX["\0"]
NEWLINE_ID = CHAR_TO_IDX["\n"]

def encode(text):
    return [CHAR_TO_IDX.get(c, CHAR_TO_IDX[" "]) for c in text]

def decode(ids):
    return "".join([IDX_TO_CHAR[i] for i in ids if i != PAD_ID])

def normalize(text):
    return " ".join(text.lower().split()).rstrip("?!. ")