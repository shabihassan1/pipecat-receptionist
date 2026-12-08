"""Short confirmation codes that survive being read out over the phone."""

from __future__ import annotations

import secrets

# No characters that look or sound alike on a call: 0/O, 1/I/L, 2/Z, 5/S,
# 8/B, 6/G. What is left still reads clearly with a phonetic alphabet.
CODE_ALPHABET = "ACDEFHJKMNPRTUVWXY3479"
CODE_LENGTH = 4


def new_code() -> str:
    """A random code like "K7P3": 22^4, about 234,000 possibilities.

    Uniqueness is checked against the database when the code is stored; this
    only has to make collisions rare.
    """
    return "".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_LENGTH))


def normalize_code(text: str) -> str:
    """A code as a caller or LLM might pass it ("k-7 p 3") in its stored form ("K7P3")."""
    return "".join(ch for ch in text.upper() if ch.isalnum())
