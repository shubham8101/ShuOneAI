"""
bpe.py
100% from-scratch Byte-Level BPE Tokenizer in pure Python (zero external libs).

Design choices:
- Base vocabulary: 256 raw UTF-8 bytes (0..255). Token 0 ('\\x00') doubles as PAD_ID,
  and token 10 ('\\n') is kept isolated by the pre-tokenizer so it stays NEWLINE_ID
  for reliable early stopping during chat generation.
- Pre-tokenizes text into chunks and merges on weighted unique chunk counts
  with an inverted index, making training fast even on 20+ MB corpora.
"""

import json
import os
import re
import time
from collections import Counter, defaultdict

PAD_ID = 0
NEWLINE_ID = 10

# Keeps newlines isolated, groups optional leading space + letters, digits, punctuation, spaces.
PRETOKEN_RE = re.compile(
    r"\n| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|[ \t]+"
)

def normalize(text):
    """Shared prompt normalizer so train and inference always match."""
    return " ".join(text.lower().split()).rstrip("?!. ")


class BPETokenizer:
    def __init__(self):
        self.merges = {}          # (int, int) -> new_id
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.vocab_size = 256

    def _get_pair_stats(self, chunks, freqs):
        stats = defaultdict(int)
        pair_to_chunks = defaultdict(set)
        for cid, tokens in enumerate(chunks):
            if len(tokens) < 2:
                continue
            freq = freqs[cid]
            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                stats[pair] += freq
                pair_to_chunks[pair].add(cid)
        return stats, pair_to_chunks

    def _merge_chunk(self, tokens, pair, new_id):
        p0, p1 = pair
        out = []
        i = 0
        n = len(tokens)
        while i < n:
            if i + 1 < n and tokens[i] == p0 and tokens[i + 1] == p1:
                out.append(new_id)
                i += 2
            else:
                out.append(tokens[i])
                i += 1
        return out

    def train(self, text, vocab_size=2048, verbose=True):
        assert vocab_size >= 256, "vocab_size must be at least 256"
        num_merges = vocab_size - 256

        t0 = time.time()
        chunk_counts = Counter(PRETOKEN_RE.findall(text))
        # Never merge isolated newline chunks or single-byte null chunks
        chunks = []
        freqs = []
        for chunk, freq in chunk_counts.items():
            if chunk == "\n" or chunk == "\x00":
                continue
            raw = list(chunk.encode("utf-8"))
            if len(raw) >= 2:
                chunks.append(raw)
                freqs.append(freq)

        if verbose:
            print(f"Unique mergeable chunks: {len(chunks):,} (tokenized in {time.time() - t0:.1f}s)")

        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}
        stats, pair_to_chunks = self._get_pair_stats(chunks, freqs)

        for m in range(num_merges):
            if not stats:
                break
            best_pair = max(stats, key=stats.get)
            best_count = stats[best_pair]
            if best_count < 2:
                if verbose:
                    print(f"Stopped early at merge {m} (max pair freq < 2)")
                break

            new_id = 256 + m
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

            # Incrementally update only chunks containing best_pair
            affected = list(pair_to_chunks.pop(best_pair, ()))
            del stats[best_pair]

            for cid in affected:
                old_tokens = chunks[cid]
                freq = freqs[cid]
                # Remove old pair contributions
                for i in range(len(old_tokens) - 1):
                    p = (old_tokens[i], old_tokens[i + 1])
                    if p != best_pair:
                        stats[p] -= freq
                        if stats[p] <= 0:
                            stats.pop(p, None)
                    pair_to_chunks[p].discard(cid)

                new_tokens = self._merge_chunk(old_tokens, best_pair, new_id)
                chunks[cid] = new_tokens

                # Add new pair contributions
                for i in range(len(new_tokens) - 1):
                    p = (new_tokens[i], new_tokens[i + 1])
                    stats[p] += freq
                    pair_to_chunks[p].add(cid)

            if verbose and ((m + 1) % 250 == 0 or m == 0 or m + 1 == num_merges):
                preview = self.vocab[new_id].decode("utf-8", errors="replace")
                print(
                    f"Merge {m + 1:4d}/{num_merges} | ID {new_id:4d} | "
                    f"freq={best_count:8,} | token={preview!r} | {time.time() - t0:.1f}s"
                )

        self.vocab_size = 256 + len(self.merges)
        if verbose:
            print(f"BPE training done! Final vocab_size: {self.vocab_size} ({time.time() - t0:.1f}s)")

    def _encode_chunk(self, raw_bytes):
        tokens = list(raw_bytes)
        if len(tokens) < 2:
            return tokens
        while len(tokens) >= 2:
            best_pair = None
            best_id = float("inf")
            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                mid = self.merges.get(pair)
                if mid is not None and mid < best_id:
                    best_id = mid
                    best_pair = pair
            if best_pair is None:
                break
            tokens = self._merge_chunk(tokens, best_pair, best_id)
        return tokens

    def encode(self, text):
        ids = []
        cache = {}
        for chunk in PRETOKEN_RE.findall(text):
            if chunk == "\n":
                ids.append(NEWLINE_ID)
                continue
            cached = cache.get(chunk)
            if cached is None:
                cached = self._encode_chunk(chunk.encode("utf-8"))
                cache[chunk] = cached
            ids.extend(cached)
        return ids

    def decode(self, ids):
        raw = b"".join(self.vocab[i] for i in ids if i != PAD_ID and i in self.vocab)
        return raw.decode("utf-8", errors="replace")

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        payload = {
            "vocab_size": self.vocab_size,
            "merges": [[p0, p1, mid] for (p0, p1), mid in sorted(self.merges.items(), key=lambda kv: kv[1])],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        tok = cls()
        tok.merges = {}
        tok.vocab = {i: bytes([i]) for i in range(256)}
        for p0, p1, mid in payload["merges"]:
            tok.merges[(p0, p1)] = mid
            tok.vocab[mid] = tok.vocab[p0] + tok.vocab[p1]
        tok.vocab_size = 256 + len(tok.merges)
        return tok


def main():
    corpus_path = "data/tinystories.txt"
    out_path = "brains/shuone_bpe_2048.json"
    vocab_size = 2048

    with open(corpus_path, "r", encoding="utf-8") as f:
        text = f.read().replace("\r\n", "\n")

    # Match pretraining cleanup
    text = text.replace("<|endoftext|>", "\n\n")
    for bad, good in {
        "\u201c": '"', "\u201d": '"',
        "\u2018": "'", "\u2019": "'",
        "\u2014": "-", "\u2013": "-",
        "\u2026": "...",
    }.items():
        text = text.replace(bad, good)

    print(f"Training BPE (vocab_size={vocab_size}) on {corpus_path} ({len(text):,} chars)...")
    tok = BPETokenizer()
    tok.train(text, vocab_size=vocab_size, verbose=True)
    tok.save(out_path)
    print(f"Saved tokenizer to {out_path}")

    # Sanity check round-trip and compression ratio
    sample_text = text[:20000]
    ids = tok.encode(sample_text)
    roundtrip = tok.decode(ids)
    assert roundtrip == sample_text, "Round-trip mismatch!"
    ratio = len(sample_text) / len(ids)
    print(f"Compression on 20k chars: {len(sample_text):,} chars -> {len(ids):,} tokens ({ratio:.2f}x)")

    tests = [
        "user: difference between ml and dl\nshuone: deep learning is a part of ml.\n",
        "user: what is wag9\nshuone: wag9 is a heavy duty electric freight locomotive.\n",
        "Once upon a time, a little robot named Tim lived in a small house.",
    ]
    print("\nSample tokenizations:")
    for t in tests:
        t_ids = tok.encode(t)
        pieces = [tok.vocab[i].decode("utf-8", errors="replace") for i in t_ids]
        assert tok.decode(t_ids) == t, f"Round-trip failed for: {t!r}"
        print(f"  {len(t):2d} chars -> {len(t_ids):2d} tokens: {pieces}")


if __name__ == "__main__":
    main()