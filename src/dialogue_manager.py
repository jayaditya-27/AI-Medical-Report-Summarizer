import uuid
from typing import Optional
from src.language_detect import detect_language
from src.symptom_extractor import extract_symptoms
from src.urgency_classifier import UrgencyClassifier, HELPLINE_RESPONSE

STATES = ["GREETING", "COLLECTING", "FOLLOWUP", "RESULT"]

GREETINGS = {
    "en": (
        "Hello! I'm a symptom triage assistant. "
        "Please describe what you're feeling. "
        "I'll help assess urgency — but I'm NOT a substitute for a doctor."
    ),
    "te": (
        "నమస్కారం! నేను లక్షణాల తీవ్రతను అంచనా వేసే సహాయకుడిని. "
        "మీకు ఏమి అనిపిస్తోందో చెప్పండి. "
        "నేను వైద్యుడిని కాదు — తీవ్రమైన విషయాల్లో వెంటనే డాక్టర్‌ని చూడండి."
    ),
}

FOLLOW_UP_TREE = {
    "fever": {
        "question": {
            "en": "How high is your fever? And how long have you had it?",
            "te": "మీకు జ్వరం ఎంత ఉంది? ఎప్పటి నుండి వస్తోంది?",
        },
        "high_risk_answers": ["104", "105", "106", "very high", "week", "weeks"],
    },
    "headache": {
        "question": {
            "en": "Did the headache come on suddenly and severely, or is it mild and gradual?",
            "te": "తలనొప్పి ఒక్కసారిగా వచ్చిందా లేదా నెమ్మదిగా వచ్చిందా?",
        },
        "high_risk_answers": ["sudden", "worst", "never had", "thunderclap"],
    },
    "chest pain": {
        "question": {
            "en": "Do you also feel pain in your left arm, jaw, or back? Any sweating or breathlessness?",
            "te": "ఎడమ చేయిలో, దవడలో లేదా వెనక్కి నొప్పి వస్తోందా? చెమట్లు పడుతున్నాయా?",
        },
        "high_risk_answers": ["yes", "left arm", "jaw", "sweating", "breathless"],
    },
    "breathlessness": {
        "question": {
            "en": "Are you struggling to speak full sentences? Did this come on suddenly?",
            "te": "మాట్లాడటానికి కష్టంగా ఉందా? ఇది ఒక్కసారిగా వచ్చిందా?",
        },
        "high_risk_answers": ["yes", "suddenly", "cannot", "can't"],
    },
    "stomach pain": {
        "question": {
            "en": "Is the pain sharp or cramping? Any vomiting or blood in stool?",
            "te": "నొప్పి తీవ్రంగా ఉందా? వాంతులు లేదా మలంలో రక్తం వస్తోందా?",
        },
        "high_risk_answers": ["blood", "severe", "sharp", "cannot move"],
    },
    "dizziness": {
        "question": {
            "en": "Did you faint or almost faint? Any chest pain or palpitations with this?",
            "te": "మీరు స్పృహ కోల్పోయారా? గుండె వేగంగా కొట్టుకుంటోందా?",
        },
        "high_risk_answers": ["fainted", "yes", "chest", "heart"],
    },
}

URGENCY_RESPONSES = {
    "HIGH": {
        "en": (
            "Based on your symptoms, this could be a MEDICAL EMERGENCY. "
            "Please call 108 (ambulance) immediately or go to the nearest emergency room NOW. "
            "Do not drive yourself."
        ),
        "te": (
            "మీ లక్షణాలు చాలా తీవ్రంగా ఉన్నాయి. వెంటనే 108 కి కాల్ చేయండి లేదా "
            "సమీపంలోని ఆస్పత్రి అత్యవసర విభాగానికి వెళ్ళండి."
        ),
    },
    "MEDIUM": {
        "en": (
            "Your symptoms suggest you should see a doctor today or visit a clinic within 24 hours. "
            "Monitor for worsening. If symptoms get worse suddenly, call 108."
        ),
        "te": (
            "మీరు ఈ రోజు లేదా రేపటిలోపు డాక్టర్‌ను చూడాలి. "
            "లక్షణాలు ఎక్కువైతే వెంటనే 108 కి కాల్ చేయండి."
        ),
    },
    "LOW": {
        "en": (
            "Your symptoms appear mild. Rest, stay hydrated, and monitor for changes. "
            "If symptoms persist beyond 3 days or worsen, consult a doctor."
        ),
        "te": (
            "మీ లక్షణాలు తేలికగా ఉన్నాయి. విశ్రాంతి తీసుకోండి, నీరు ఎక్కువగా తాగండి. "
            "3 రోజులకు మించి ఉంటే డాక్టర్‌ను సంప్రదించండి."
        ),
    },
}

DISCLAIMER = {
    "en": "IMPORTANT: This is NOT medical advice. Always consult a qualified doctor for diagnosis.",
    "te": "గమనిక: ఇది వైద్య సలహా కాదు. రోగ నిర్ధారణ కోసం అర్హత కలిగిన వైద్యుడిని సంప్రదించండి.",
}

NO_SYMPTOMS_RESPONSE = {
    "en": "I couldn't identify specific symptoms. Could you describe what you're feeling in more detail?",
    "te": "నేను లక్షణాలను గుర్తించలేకపోయాను. దయచేసి మీకు ఏమి అనిపిస్తోందో వివరంగా చెప్పండి.",
}


class DialogueManager:
    def __init__(self):
        self.sessions: dict = {}
        self.classifier = UrgencyClassifier()

    def create_session(self) -> str:
        session_id = str(uuid.uuid4())
        self.sessions[session_id] = {
            "state": "GREETING",
            "language": "en",
            "symptoms": [],
            "symptom_texts": [],
            "asked_followups": [],
            "history": [],
            "urgency_result": None,
        }
        return session_id

    def get_session(self, session_id: str) -> dict:
        if session_id not in self.sessions:
            self.sessions[session_id] = {
                "state": "GREETING",
                "language": "en",
                "symptoms": [],
                "symptom_texts": [],
                "asked_followups": [],
                "history": [],
                "urgency_result": None,
            }
        return self.sessions[session_id]

    def process(self, session_id: str, user_message: str) -> dict:
        session = self.get_session(session_id)
        lang = detect_language(user_message)
        session["language"] = lang
        session["history"].append({"role": "user", "content": user_message})

        safety = self.classifier.is_safety_concern(user_message)
        if safety:
            response = HELPLINE_RESPONSE.get(lang, HELPLINE_RESPONSE["en"])
            session["state"] = "RESULT"
            session["history"].append({"role": "assistant", "content": response})
            return {"response": response, "urgency": "SAFETY", "confidence": 1.0, "state": "RESULT"}

        extracted = extract_symptoms(user_message, lang)
        for symptom in extracted["symptoms"]:
            if symptom not in session["symptoms"]:
                session["symptoms"].append(symptom)
        session["symptom_texts"].append(user_message)

        if session["state"] == "GREETING":
            session["state"] = "COLLECTING"

        followup = self._get_next_followup(session)
        if followup:
            session["state"] = "FOLLOWUP"
            response = followup
            session["history"].append({"role": "assistant", "content": response})
            return {"response": response, "urgency": None, "confidence": None, "state": "FOLLOWUP"}

        return self._generate_result(session)

    def _get_next_followup(self, session: dict) -> Optional[str]:
        lang = session["language"]
        for symptom, data in FOLLOW_UP_TREE.items():
            if symptom in session["symptoms"] and symptom not in session["asked_followups"]:
                session["asked_followups"].append(symptom)
                return data["question"][lang]
        return None

    def _generate_result(self, session: dict) -> dict:
        lang = session["language"]
        full_text = " ".join(session["symptom_texts"])

        if not session["symptoms"]:
            response = NO_SYMPTOMS_RESPONSE[lang]
            session["history"].append({"role": "assistant", "content": response})
            return {"response": response, "urgency": None, "confidence": None, "state": "COLLECTING"}

        result = self.classifier.classify(full_text, session["symptoms"])
        session["urgency_result"] = result
        session["state"] = "RESULT"

        urgency = result["urgency"]
        urgency_msg = URGENCY_RESPONSES.get(urgency, {}).get(lang, "Please consult a doctor.")
        disclaimer = DISCLAIMER[lang]
        response = f"{urgency_msg}\n\n{disclaimer}"

        session["history"].append({"role": "assistant", "content": response})
        return {
            "response": response,
            "urgency": urgency,
            "confidence": result.get("confidence"),
            "state": "RESULT",
        }

    def start_greeting(self, session_id: str) -> str:
        session = self.get_session(session_id)
        lang = session.get("language", "en")
        greeting = GREETINGS[lang]
        session["history"].append({"role": "assistant", "content": greeting})
        return greeting


if __name__ == "__main__":
    dm = DialogueManager()
    sid = dm.create_session()

    print("Bot:", dm.start_greeting(sid))
    conversation = [
        "I have chest pain and difficulty breathing",
        "Yes, I also feel pain in my left arm",
    ]
    for msg in conversation:
        print(f"\nUser: {msg}")
        result = dm.process(sid, msg)
        print(f"Bot: {result['response']}")
        print(f"State: {result['state']} | Urgency: {result['urgency']}")
