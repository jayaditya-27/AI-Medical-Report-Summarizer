import re
from langdetect import detect, DetectorFactory

DetectorFactory.seed = 42

TELUGU_UNICODE = re.compile(r"[\u0C00-\u0C7F]")
HINDI_UNICODE = re.compile(r"[\u0900-\u097F]")

SUPPORTED_LANGS = {"en", "te", "hi"}

def detect_language(text: str) -> str:
    """
    Detect language of input text.
    Returns: 'te' for Telugu, 'hi' for Hindi, 'en' for English (default)
    Telugu/Hindi script detection is used first — it's nearly 100% accurate.
    """
    if not text or not text.strip():
        return "en"

    if TELUGU_UNICODE.search(text):
        return "te"

    if HINDI_UNICODE.search(text):
        return "hi"

    try:
        lang = detect(text)
        return lang if lang in SUPPORTED_LANGS else "en"
    except Exception:
        return "en"


if __name__ == "__main__":
    tests = [
        ("I have a headache and fever", "en"),
        ("రెండు రోజులుగా తల నొప్పి వస్తోంది", "te"),
        ("मुझे बुखार है", "hi"),
    ]
    for text, expected in tests:
        result = detect_language(text)
        status = "PASS" if result == expected else "FAIL"
        print(f"[{status}] '{text[:40]}' → {result} (expected {expected})")
