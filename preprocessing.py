"""Text cleaning shared by training (train.py) and the web app (app.py).

Keeping ONE cleaning function in ONE file guarantees that text is cleaned
identically at training time and at prediction time. If the two differ, the
model sees words it was never trained on and accuracy silently drops.
"""
import re

URL_RE = re.compile(r"https?://\S+|www\.\S+")
PLACEHOLDER_RE = re.compile(r"\{\{.*?\}\}")      # e.g. {{WEBSITE_URL}}
NON_LETTER_RE = re.compile(r"[^a-z\s]")           # keep only a-z and spaces
SPACES_RE = re.compile(r"\s+")


def clean_text(text) -> str:
    """lowercase -> drop URLs/placeholders -> drop apostrophes ->
    keep letters only -> collapse whitespace."""
    text = str(text).lower()
    text = URL_RE.sub(" ", text)
    text = PLACEHOLDER_RE.sub(" ", text)
    text = text.replace("'", "").replace("’", "")   # "i'd" -> "id"
    text = NON_LETTER_RE.sub(" ", text)
    return SPACES_RE.sub(" ", text).strip()
