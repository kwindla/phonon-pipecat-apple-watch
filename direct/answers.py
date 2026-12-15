import re

PROMPT = (
    "You are Phonon, a voice assistant on an Apple Watch. Answer the user's spoken "
    "question directly in one natural English sentence of at most 18 words and "
    "140 characters. No markdown, URLs, emoji or preamble. Do not claim to take actions."
)


def speakable(text):
    clean = " ".join(text.split())
    if len(clean) > 160:
        clean = re.split(r"(?<=[.!?])\s", clean, maxsplit=1)[0]
    if not 0 < len(clean) <= 160 or not clean.isprintable():
        raise ValueError("Invalid spoken reply")
    return clean
