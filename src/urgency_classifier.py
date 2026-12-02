import os
import json
from typing import Optional
import torch
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from torch.utils.data import Dataset
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import numpy as np

LABELS = {0: "LOW", 1: "MEDIUM", 2: "HIGH"}
LABEL_MAP = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
MODEL_PATH = "models/classifier"

RED_FLAG_COMBOS = [
    ["chest pain", "left arm"],
    ["chest pain", "breathlessness"],
    ["chest pain", "sweating"],
    ["difficulty breathing"],
    ["shortness of breath"],
    ["loss of consciousness"],
    ["severe bleeding"],
    ["stroke", "face drooping"],
    ["seizure"],
    ["unconscious"],
    ["not breathing"],
]

HIGH_SINGLE_SYMPTOMS = [
    "chest pain",
    "heart attack",
    "stroke",
    "seizure",
    "anaphylaxis",
    "severe allergic reaction",
]

SAFETY_KEYWORDS = [
    "suicide", "self harm", "self-harm", "kill myself",
    "want to die", "end my life",
]

HELPLINE_RESPONSE = {
    "en": (
        "I noticed something in what you said that concerns me deeply. "
        "Please reach out to iCall (India): 9152987821 or Vandrevala Foundation: 1860-2662-345. "
        "They are available 24/7. You are not alone."
    ),
    "te": (
        "మీరు చెప్పింది నన్ను ఆందోళనకు గురిచేసింది. "
        "దయచేసి iCall కి సంప్రదించండి: 9152987821. "
        "మీరు ఒంటరిగా లేరు."
    ),
}


class SymptomDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.encodings = tokenizer(
            texts, truncation=True, padding=True, max_length=max_len
        )
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


class UrgencyClassifier:
    def __init__(self, model_path: str = MODEL_PATH):
        self.model_path = model_path
        self.tokenizer = None
        self.model = None
        self._load_model()

    def _load_model(self):
        """Load fine-tuned model if it exists, else use base BERT."""
        path = self.model_path if os.path.exists(self.model_path) else "bert-base-uncased"
        print(f"Loading classifier from: {path}")
        self.tokenizer = BertTokenizer.from_pretrained(path)
        try:
            self.model = BertForSequenceClassification.from_pretrained(
                path, num_labels=3
            )
            self.model.eval()
        except Exception as e:
            print(f"Could not load fine-tuned model: {e}")
            print("Using rule-based fallback only.")
            self.model = None

    def is_safety_concern(self, text: str) -> Optional[str]:
        """Check for self-harm language — highest priority override."""
        text_lower = text.lower()
        for keyword in SAFETY_KEYWORDS:
            if keyword in text_lower:
                return "SAFETY"
        return None

    def is_red_flag(self, symptoms: list) -> bool:
        """Check hardcoded red-flag symptom combinations."""
        symptoms_lower = [s.lower() for s in symptoms]
        text = " ".join(symptoms_lower)

        for single in HIGH_SINGLE_SYMPTOMS:
            if single in text:
                return True

        for combo in RED_FLAG_COMBOS:
            if all(term in text for term in combo):
                return True

        return False

    def classify(self, symptom_text: str, symptoms_list: list = None) -> dict:
        """
        Classify urgency level from symptom text.
        Returns: {"urgency": str, "confidence": float, "red_flag": bool}
        """
        safety = self.is_safety_concern(symptom_text)
        if safety:
            return {
                "urgency": "SAFETY",
                "confidence": 1.0,
                "red_flag": True,
                "is_safety": True,
            }

        if symptoms_list and self.is_red_flag(symptoms_list):
            return {
                "urgency": "HIGH",
                "confidence": 1.0,
                "red_flag": True,
                "is_safety": False,
            }

        if self.model is None:
            return self._rule_based_classify(symptom_text)

        try:
            inputs = self.tokenizer(
                symptom_text,
                return_tensors="pt",
                truncation=True,
                max_length=128,
                padding=True,
            )
            with torch.no_grad():
                logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=1)[0]
            label_id = int(probs.argmax().item())
            return {
                "urgency": LABELS[label_id],
                "confidence": round(float(probs[label_id].item()), 2),
                "red_flag": False,
                "is_safety": False,
            }
        except Exception as e:
            print(f"Model inference error: {e}")
            return self._rule_based_classify(symptom_text)

    def _rule_based_classify(self, text: str) -> dict:
        """Fallback rule-based classifier."""
        text_lower = text.lower()
        high_words = ["severe", "terrible", "unbearable", "worst", "excruciating", "cannot breathe"]
        low_words = ["mild", "slight", "little", "minor", "a bit"]

        if any(w in text_lower for w in high_words):
            return {"urgency": "HIGH", "confidence": 0.75, "red_flag": False, "is_safety": False}
        if any(w in text_lower for w in low_words):
            return {"urgency": "LOW", "confidence": 0.75, "red_flag": False, "is_safety": False}
        return {"urgency": "MEDIUM", "confidence": 0.6, "red_flag": False, "is_safety": False}

    def train(self, csv_path: str):
        """Fine-tune BERT on labeled symptom dataset."""
        df = pd.read_csv(csv_path)
        df = df.dropna(subset=["symptom_text", "urgency_level"])
        df["label"] = df["urgency_level"].map(LABEL_MAP)
        df = df.dropna(subset=["label"])

        texts = df["symptom_text"].tolist()
        labels = df["label"].astype(int).tolist()

        train_texts, val_texts, train_labels, val_labels = train_test_split(
            texts, labels, test_size=0.2, random_state=42, stratify=labels
        )

        tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
        train_dataset = SymptomDataset(train_texts, train_labels, tokenizer)
        val_dataset = SymptomDataset(val_texts, val_labels, tokenizer)

        model = BertForSequenceClassification.from_pretrained(
            "bert-base-uncased", num_labels=3
        )

        args = TrainingArguments(
            output_dir=self.model_path,
            num_train_epochs=4,
            per_device_train_batch_size=16,
            per_device_eval_batch_size=16,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            logging_dir="logs",
            logging_steps=10,
        )

        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
        )

        print("Training started...")
        trainer.train()
        trainer.save_model(self.model_path)
        tokenizer.save_pretrained(self.model_path)
        print(f"Model saved to {self.model_path}")

        preds = trainer.predict(val_dataset)
        pred_labels = np.argmax(preds.predictions, axis=1)
        print("\nClassification Report:")
        print(classification_report(val_labels, pred_labels, target_names=["LOW", "MEDIUM", "HIGH"]))


if __name__ == "__main__":
    clf = UrgencyClassifier()
    tests = [
        (["chest pain", "breathlessness"], "chest pain and breathlessness"),
        (["headache"], "mild headache since morning"),
        (["fever", "cough"], "fever and cough for 2 days"),
    ]
    for symptoms, text in tests:
        result = clf.classify(text, symptoms)
        print(f"Input: {text}")
        print(f"Result: {result}\n")
