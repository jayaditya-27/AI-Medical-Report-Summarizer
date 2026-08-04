"""
Medical Knowledge Base using FAISS + Sentence Transformers (RAG)
Stores medical documents as embeddings and retrieves relevant
context for symptom queries.

Usage:
    kb = KnowledgeBase()
    kb.build()                          # first time — builds the index
    results = kb.query("chest pain")    # retrieve relevant docs
"""

import os
import json
import pickle
from typing import Optional
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    print("Warning: faiss-cpu or sentence-transformers not installed.")
    print("Run: pip install faiss-cpu sentence-transformers")


INDEX_PATH = "models/knowledge_base/faiss.index"
DOCS_PATH  = "models/knowledge_base/documents.pkl"
MODEL_NAME = "all-MiniLM-L6-v2"   # fast, small, good quality

MEDICAL_KNOWLEDGE = [
    {
        "id": "chest_pain_emergency",
        "category": "emergency",
        "title": "Chest pain — when it is an emergency",
        "content": (
            "Chest pain accompanied by pain radiating to the left arm, jaw, or back, "
            "sweating, breathlessness, or nausea is a medical emergency. "
            "This may indicate a heart attack. Call 108 immediately. "
            "Do not drive yourself. Chew an aspirin if available and not allergic."
        ),
        "urgency": "HIGH",
        "keywords": ["chest pain", "heart attack", "left arm", "cardiac"],
    },
    {
        "id": "breathlessness_emergency",
        "category": "emergency",
        "title": "Difficulty breathing — emergency signs",
        "content": (
            "Sudden severe breathlessness, inability to speak full sentences, "
            "blue lips or fingertips, or breathlessness with chest pain is an emergency. "
            "Call 108 immediately. Sit upright and stay calm. "
            "Causes include asthma attack, pulmonary embolism, or heart failure."
        ),
        "urgency": "HIGH",
        "keywords": ["breathlessness", "difficulty breathing", "shortness of breath"],
    },
    {
        "id": "stroke_signs",
        "category": "emergency",
        "title": "Stroke — FAST test",
        "content": (
            "Use the FAST test: Face drooping on one side, Arm weakness, Speech slurred, "
            "Time to call 108. Other signs: sudden severe headache, vision loss, confusion, "
            "inability to walk. Every minute matters — brain cells die rapidly without blood supply. "
            "Do not give food or water. Note the exact time symptoms started."
        ),
        "urgency": "HIGH",
        "keywords": ["stroke", "face drooping", "arm weakness", "speech slurred", "FAST"],
    },
    {
        "id": "fever_adults",
        "category": "general",
        "title": "Fever in adults — when to worry",
        "content": (
            "A fever above 38.5°C (101.3°F) needs monitoring. "
            "Fever above 39.5°C (103°F) lasting more than 3 days requires a doctor visit. "
            "Warning signs: stiff neck with fever (meningitis risk), rash, difficulty breathing, "
            "confusion, or fever in someone with a weak immune system. "
            "Home care: paracetamol, rest, plenty of fluids. Avoid aspirin in children."
        ),
        "urgency": "MEDIUM",
        "keywords": ["fever", "temperature", "chills", "paracetamol"],
    },
    {
        "id": "headache_red_flags",
        "category": "general",
        "title": "Headache — red flags vs common",
        "content": (
            "Thunderclap headache (sudden, worst headache of life) needs emergency care — "
            "possible subarachnoid haemorrhage. Also emergency: headache with fever and stiff neck, "
            "headache with vision changes, or headache after head injury. "
            "Common tension headaches are mild to moderate, respond to paracetamol, and improve with rest. "
            "Migraines involve throbbing pain, nausea, and light sensitivity."
        ),
        "urgency": "MEDIUM",
        "keywords": ["headache", "migraine", "thunderclap", "worst headache"],
    },
    {
        "id": "stomach_pain",
        "category": "general",
        "title": "Stomach and abdominal pain",
        "content": (
            "Severe sudden abdominal pain, pain with fever, blood in stool or vomit, "
            "or inability to pass gas/stool needs urgent care. "
            "Appendicitis: pain starts around navel and moves to lower right, with fever and nausea. "
            "Mild stomach pain after eating may be indigestion — try antacids, avoid fatty foods. "
            "Persistent pain beyond 24 hours should be evaluated by a doctor."
        ),
        "urgency": "MEDIUM",
        "keywords": ["stomach pain", "abdominal pain", "appendicitis", "nausea", "vomiting"],
    },
    {
        "id": "home_care_cold",
        "category": "home_care",
        "title": "Cold and mild respiratory symptoms — home care",
        "content": (
            "Common cold typically resolves in 7–10 days. "
            "Home care: rest, warm fluids, steam inhalation, honey-ginger tea. "
            "Paracetamol for fever or throat pain. Avoid antibiotics — colds are viral. "
            "See a doctor if: fever above 39°C, symptoms worsen after day 5, "
            "ear pain, or difficulty breathing develops."
        ),
        "urgency": "LOW",
        "keywords": ["cold", "cough", "runny nose", "sore throat", "mild fever"],
    },
    {
        "id": "home_care_headache",
        "category": "home_care",
        "title": "Mild headache — home care",
        "content": (
            "Tension headaches are the most common type. "
            "Home care: rest in a quiet dark room, paracetamol 500mg–1g, "
            "stay hydrated, apply cold or warm compress to forehead, "
            "reduce screen time, gentle neck stretches. "
            "If headache occurs frequently (more than 15 days/month), consult a doctor."
        ),
        "urgency": "LOW",
        "keywords": ["mild headache", "tension headache", "paracetamol"],
    },
    {
        "id": "home_care_fever_mild",
        "category": "home_care",
        "title": "Mild fever — home care",
        "content": (
            "For fever below 38.5°C with no other serious symptoms: "
            "rest, drink plenty of water or ORS, wear light clothing, "
            "paracetamol every 6 hours if uncomfortable. "
            "Monitor temperature every 4 hours. "
            "Eat light food — rice, curd, soup. Avoid caffeinated drinks."
        ),
        "urgency": "LOW",
        "keywords": ["mild fever", "low grade fever", "home care", "paracetamol", "ORS"],
    },
    {
        "id": "dehydration",
        "category": "general",
        "title": "Dehydration — signs and treatment",
        "content": (
            "Signs of dehydration: dark urine, dry mouth, dizziness, fatigue, "
            "rapid heartbeat. Severe: confusion, no urination in 8+ hours, sunken eyes. "
            "Treatment: ORS (oral rehydration solution) — mix 1L water, 6 tsp sugar, 0.5 tsp salt. "
            "Sip slowly every 5–10 minutes. Avoid sugary drinks. "
            "IV fluids needed for severe dehydration — go to a clinic."
        ),
        "urgency": "MEDIUM",
        "keywords": ["dehydration", "diarrhea", "vomiting", "ORS", "dark urine"],
    },
    {
        "id": "diabetes_symptoms",
        "category": "chronic",
        "title": "Diabetes warning signs",
        "content": (
            "Undiagnosed diabetes symptoms: excessive thirst, frequent urination, "
            "unexplained weight loss, blurred vision, slow healing wounds, fatigue. "
            "Diabetic emergency: very high blood sugar (hyperglycaemia) — confusion, "
            "fruity breath, nausea. Low blood sugar (hypoglycaemia) — shaking, sweating, "
            "confusion — give sugar immediately (glucose tablets, juice, sugar water)."
        ),
        "urgency": "MEDIUM",
        "keywords": ["diabetes", "blood sugar", "thirst", "urination", "hypoglycaemia"],
    },
    {
        "id": "allergic_reaction",
        "category": "emergency",
        "title": "Severe allergic reaction (anaphylaxis)",
        "content": (
            "Anaphylaxis is life-threatening. Signs: throat swelling, difficulty breathing, "
            "hives, rapid heartbeat, drop in blood pressure, after exposure to allergen. "
            "Action: call 108 immediately. If epinephrine (adrenaline) auto-injector available, use it. "
            "Lay person flat with legs raised. Do not give water or food. "
            "Common triggers: bee stings, peanuts, shellfish, latex, certain medications."
        ),
        "urgency": "HIGH",
        "keywords": ["allergy", "anaphylaxis", "throat swelling", "hives", "bee sting"],
    },
    {
        "id": "mental_health_crisis",
        "category": "safety",
        "title": "Mental health crisis — helplines India",
        "content": (
            "If you or someone is experiencing a mental health crisis or suicidal thoughts, "
            "please reach out immediately. "
            "iCall (TISS): 9152987821 — Mon-Sat 8am-10pm. "
            "Vandrevala Foundation: 1860-2662-345 — 24/7. "
            "NIMHANS: 080-46110007. "
            "AASRA: 9820466627 — 24/7. "
            "You are not alone. Please speak to someone."
        ),
        "urgency": "SAFETY",
        "keywords": ["mental health", "crisis", "suicide", "self harm", "depression"],
    },
    {
        "id": "when_to_call_108",
        "category": "emergency",
        "title": "When to call 108 (India emergency number)",
        "content": (
            "Call 108 immediately for: chest pain, difficulty breathing, stroke symptoms, "
            "severe bleeding that won't stop, loss of consciousness, severe allergic reaction, "
            "poisoning or overdose, serious injury or burns, seizure lasting more than 5 minutes, "
            "severe abdominal pain. "
            "108 is free from all phones across India. Stay calm and give your location clearly."
        ),
        "urgency": "HIGH",
        "keywords": ["108", "ambulance", "emergency", "call for help"],
    },
    {
        "id": "nearest_clinic",
        "category": "guidance",
        "title": "When to visit a clinic (not emergency)",
        "content": (
            "Visit a clinic or PHC (Primary Health Centre) for: "
            "fever lasting more than 2 days, persistent cough, ear pain, "
            "urinary pain, skin rash spreading, eye infection, "
            "wounds that are not healing, mild injuries. "
            "In Telangana: Basthi Dawakhana clinics are free government clinics in urban areas. "
            "PHCs in villages provide free consultation. CGHS covers government employees."
        ),
        "urgency": "MEDIUM",
        "keywords": ["clinic", "PHC", "doctor visit", "Basthi Dawakhana", "Telangana"],
    },
]


class KnowledgeBase:
    def __init__(
        self,
        index_path: str = INDEX_PATH,
        docs_path: str = DOCS_PATH,
        model_name: str = MODEL_NAME,
    ):
        self.index_path = index_path
        self.docs_path = docs_path
        self.model_name = model_name
        self.documents = []
        self.index = None
        self.embedder = None
        self._ready = False

        if FAISS_AVAILABLE:
            self._load_or_build()
        else:
            print("FAISS not available — using keyword fallback only.")

    def _load_or_build(self):
        """Load existing index or build a new one."""
        if os.path.exists(self.index_path) and os.path.exists(self.docs_path):
            self._load()
        else:
            self.build()

    def _load(self):
        """Load FAISS index and documents from disk."""
        try:
            self.index = faiss.read_index(self.index_path)
            with open(self.docs_path, "rb") as f:
                self.documents = pickle.load(f)
            self.embedder = SentenceTransformer(self.model_name)
            self._ready = True
            print(f"Knowledge base loaded: {len(self.documents)} documents.")
        except Exception as e:
            print(f"Could not load knowledge base: {e}. Rebuilding...")
            self.build()

    def build(self, extra_documents: list = None):
        """
        Build the FAISS index from MEDICAL_KNOWLEDGE + any extra documents.
        extra_documents: list of dicts with keys: id, title, content, urgency, keywords
        """
        if not FAISS_AVAILABLE:
            print("Cannot build — faiss-cpu not installed.")
            return

        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)

        self.documents = MEDICAL_KNOWLEDGE.copy()
        if extra_documents:
            self.documents.extend(extra_documents)

        print(f"Building knowledge base with {len(self.documents)} documents...")
        self.embedder = SentenceTransformer(self.model_name)

        texts = [f"{doc['title']}. {doc['content']}" for doc in self.documents]
        embeddings = self.embedder.encode(texts, show_progress_bar=True, normalize_embeddings=True)
        embeddings = np.array(embeddings, dtype=np.float32)

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)   # inner product = cosine similarity (with normalized vecs)
        self.index.add(embeddings)

        faiss.write_index(self.index, self.index_path)
        with open(self.docs_path, "wb") as f:
            pickle.dump(self.documents, f)

        self._ready = True
        print(f"Knowledge base built and saved. Index size: {self.index.ntotal}")

    def query(self, query_text: str, top_k: int = 3, urgency_filter: str = None) -> list:
        """
        Retrieve top_k most relevant documents for a query.
        Optionally filter by urgency level (HIGH, MEDIUM, LOW).
        Returns list of dicts with doc info + similarity score.
        """
        if self._ready and self.embedder and self.index:
            return self._faiss_query(query_text, top_k, urgency_filter)
        else:
            return self._keyword_query(query_text, top_k, urgency_filter)

    def _faiss_query(self, query_text: str, top_k: int, urgency_filter: str) -> list:
        query_vec = self.embedder.encode([query_text], normalize_embeddings=True)
        query_vec = np.array(query_vec, dtype=np.float32)

        search_k = top_k * 3 if urgency_filter else top_k
        scores, indices = self.index.search(query_vec, search_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.documents):
                continue
            doc = self.documents[idx]
            if urgency_filter and doc.get("urgency") != urgency_filter:
                continue
            results.append({
                "id": doc["id"],
                "title": doc["title"],
                "content": doc["content"],
                "urgency": doc.get("urgency"),
                "category": doc.get("category"),
                "score": round(float(score), 3),
            })
            if len(results) >= top_k:
                break

        return results

    def _keyword_query(self, query_text: str, top_k: int, urgency_filter: str) -> list:
        """Fallback keyword search when FAISS is not available."""
        query_lower = query_text.lower()
        scored = []
        for doc in self.documents:
            if urgency_filter and doc.get("urgency") != urgency_filter:
                continue
            score = 0
            for kw in doc.get("keywords", []):
                if kw in query_lower:
                    score += 1
            if query_lower in doc["content"].lower():
                score += 2
            if score > 0:
                scored.append((score, doc))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "id": d["id"],
                "title": d["title"],
                "content": d["content"],
                "urgency": d.get("urgency"),
                "category": d.get("category"),
                "score": s,
            }
            for s, d in scored[:top_k]
        ]

    def get_home_care_advice(self, symptoms: list) -> Optional[str]:
        """Return concise home care advice for a list of symptoms."""
        if not symptoms:
            return None
        query = " ".join(symptoms)
        results = self.query(query, top_k=2, urgency_filter="LOW")
        if results:
            return results[0]["content"]
        return None

    def get_emergency_info(self, symptoms: list) -> Optional[str]:
        """Return emergency information for high-urgency symptoms."""
        if not symptoms:
            return None
        query = " ".join(symptoms)
        results = self.query(query, top_k=1, urgency_filter="HIGH")
        if results:
            return results[0]["content"]
        return None

    def add_document(self, doc: dict):
        """
        Add a single document to the knowledge base.
        doc must have: id, title, content, urgency, keywords
        """
        required = {"id", "title", "content"}
        if not required.issubset(doc.keys()):
            raise ValueError(f"Document must have keys: {required}")

        self.documents.append(doc)
        if self._ready and self.embedder:
            text = f"{doc['title']}. {doc['content']}"
            vec = self.embedder.encode([text], normalize_embeddings=True)
            vec = np.array(vec, dtype=np.float32)
            self.index.add(vec)
            faiss.write_index(self.index, self.index_path)
            with open(self.docs_path, "wb") as f:
                pickle.dump(self.documents, f)
            print(f"Document '{doc['id']}' added and index updated.")


if __name__ == "__main__":
    print("Building knowledge base...")
    kb = KnowledgeBase()

    print("\n--- Test queries ---\n")
    queries = [
        "chest pain left arm sweating",
        "mild headache since morning",
        "high fever for 3 days",
        "difficulty breathing suddenly",
    ]

    for q in queries:
        print(f"Query: {q}")
        results = kb.query(q, top_k=2)
        for r in results:
            print(f"  [{r['urgency']}] {r['title']} (score: {r['score']})")
        print()
