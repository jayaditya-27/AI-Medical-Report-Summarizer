import re
from typing import Optional
import spacy

try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    from spacy.cli import download
    download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

SYMPTOM_KEYWORDS = {
    "headache", "head ache", "migraine",
    "fever", "temperature", "chills",
    "cough", "cold", "runny nose", "sore throat",
    "chest pain", "chest tightness", "palpitations",
    "breathlessness", "difficulty breathing", "shortness of breath",
    "nausea", "vomiting", "stomach pain", "abdominal pain",
    "diarrhea", "constipation",
    "fatigue", "tiredness", "weakness",
    "dizziness", "fainting", "lightheadedness",
    "rash", "itching", "swelling",
    "back pain", "joint pain", "muscle pain",
    "blurred vision", "eye pain",
    "ear pain", "hearing loss",
    "urinary pain", "frequent urination",
    "numbness", "tingling",
}

TELUGU_SYMPTOMS = {
    "తల నొప్పి": "headache",
    "జ్వరం": "fever",
    "దగ్గు": "cough",
    "గొంతు నొప్పి": "sore throat",
    "వాంతులు": "vomiting",
    "వికారం": "nausea",
    "అలసట": "fatigue",
    "కడుపు నొప్పి": "stomach pain",
    "శ్వాస తీసుకోవడం కష్టం": "difficulty breathing",
    "గుండె నొప్పి": "chest pain",
    "వెన్ను నొప్పి": "back pain",
    "కాలు నొప్పి": "leg pain",
    "నీరసం": "weakness",
}

SEVERITY_WORDS = {
    "severe", "terrible", "worst", "excruciating", "unbearable",
    "mild", "slight", "little", "minor",
    "moderate", "bad", "sharp", "dull", "throbbing",
}

DURATION_PATTERNS = [
    r"\b(\d+)\s*(day|days|hour|hours|week|weeks|month|months)\b",
    r"\bsince\s+(morning|yesterday|last\s+\w+)\b",
    r"\bfor\s+(\d+\s+\w+)\b",
]


def extract_symptoms(text: str, language: str = "en") -> dict:
    """
    Extract symptoms, duration, severity and body parts from text.
    Supports English and Telugu.
    Returns a structured dict.
    """
    result = {
        "symptoms": [],
        "duration": None,
        "severity": None,
        "body_parts": [],
        "raw_text": text,
    }

    text_lower = text.lower()

    if language == "te":
        for telugu_term, english_equiv in TELUGU_SYMPTOMS.items():
            if telugu_term in text:
                if english_equiv not in result["symptoms"]:
                    result["symptoms"].append(english_equiv)

    for symptom in sorted(SYMPTOM_KEYWORDS, key=len, reverse=True):
        if symptom in text_lower:
            if symptom not in result["symptoms"]:
                result["symptoms"].append(symptom)

    for word in SEVERITY_WORDS:
        if word in text_lower:
            result["severity"] = word
            break

    for pattern in DURATION_PATTERNS:
        match = re.search(pattern, text_lower)
        if match:
            result["duration"] = match.group(0)
            break

    if language == "en":
        doc = nlp(text)
        body_part_indicators = {"BODY", "ORG"}
        for ent in doc.ents:
            if ent.label_ in body_part_indicators:
                result["body_parts"].append(ent.text.lower())

    return result


if __name__ == "__main__":
    tests = [
        ("I have had a severe headache and fever for 3 days", "en"),
        ("I feel mild chest pain since morning", "en"),
        ("రెండు రోజులుగా జ్వరం మరియు తల నొప్పి వస్తోంది", "te"),
    ]
    for text, lang in tests:
        result = extract_symptoms(text, lang)
        print(f"\nInput: {text}")
        print(f"Symptoms: {result['symptoms']}")
        print(f"Duration: {result['duration']}")
        print(f"Severity: {result['severity']}")
        
