"""
Strict character-level tokenizer:
  lowercase (a-z) + uppercase (A-Z) + numbers (0-9) + punctuation + special tokens.
"""

import string
from typing import List

SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>"]
PUNCT_AND_SPACE = " .,?!:;'-+*/=()[]<>|_\n"
CHARS = (
    list(string.ascii_lowercase)
    + list(string.ascii_uppercase)
    + list(string.digits)
    + list(PUNCT_AND_SPACE)
)

VOCAB = SPECIAL_TOKENS + CHARS
VOCAB_SIZE = len(VOCAB)

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2

STOI = {ch: i for i, ch in enumerate(VOCAB)}
ITOS = {i: ch for i, ch in enumerate(VOCAB)}


def encode(text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
    ids = [STOI[ch] for ch in text]
    if add_bos:
        ids = [BOS_ID] + ids
    if add_eos:
        ids = ids + [EOS_ID]
    return ids


def decode(ids: List[int], stop_at_eos: bool = True) -> str:
    out = []
    for i in ids:
        if stop_at_eos and i == EOS_ID:
            break
        if i in (PAD_ID, BOS_ID, EOS_ID):
            continue
        out.append(ITOS[i])
    return "".join(out)
