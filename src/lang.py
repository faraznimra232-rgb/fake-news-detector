"""Tiny language guesser. The models are trained on English news, so we warn the
user when the pasted text is Urdu script or Roman Urdu instead of silently giving
a meaningless prediction."""
import re

URDU_SCRIPT_RE = re.compile(r"[\u0600-\u06FF]")
WORD_RE = re.compile(r"[a-zA-Z']+")

EN_WORDS = {
    "the", "of", "and", "to", "in", "is", "that", "for", "it", "was", "on", "with",
    "as", "by", "at", "from", "his", "her", "they", "this", "are", "be", "said",
    "has", "have", "had", "will", "not", "but", "an", "or", "who", "were",
}
ROMAN_URDU_WORDS = {
    "hai", "hain", "ka", "ki", "ke", "ko", "se", "mein", "main", "ne", "par", "aur",
    "nahi", "nahin", "kya", "yeh", "ye", "wo", "woh", "bhi", "tha", "thi", "hua",
    "hui", "kar", "kia", "kiya", "gaya", "gayi", "liye", "sath", "lekin", "ab",
    "tak", "wala", "wali", "unho", "unhon", "ap", "aap", "hum", "ham", "mulk",
}


def detect_language(text: str) -> str:
    """Return 'english', 'urdu_script', 'roman_urdu' or 'unknown'."""
    if not text or not text.strip():
        return "unknown"
    letters = sum(c.isalpha() for c in text) or 1
    if len(URDU_SCRIPT_RE.findall(text)) / letters > 0.3:
        return "urdu_script"
    words = [w.lower() for w in WORD_RE.findall(text)]
    if len(words) < 8:
        return "unknown"
    en = sum(w in EN_WORDS for w in words) / len(words)
    ur = sum(w in ROMAN_URDU_WORDS for w in words) / len(words)
    if ur > 0.12 and ur > en:
        return "roman_urdu"
    return "english" if en > 0.12 else "unknown"
