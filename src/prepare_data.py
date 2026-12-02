import pandas as pd
import os

SAMPLE_DATA = [
    ("chest pain radiating to left arm", "en", "HIGH"),
    ("difficulty breathing and cannot speak", "en", "HIGH"),
    ("severe head pain came on suddenly", "en", "HIGH"),
    ("fainting and loss of consciousness", "en", "HIGH"),
    ("bleeding that wont stop", "en", "HIGH"),
    ("seizure or convulsion", "en", "HIGH"),
    ("high fever above 104 for a week", "en", "HIGH"),
    ("severe abdominal pain with blood in stool", "en", "HIGH"),
    ("unbearable chest tightness with sweating", "en", "HIGH"),
    ("fever for 2 days and cough", "en", "MEDIUM"),
    ("headache since morning and mild nausea", "en", "MEDIUM"),
    ("stomach pain and vomiting since yesterday", "en", "MEDIUM"),
    ("ear pain and mild hearing loss", "en", "MEDIUM"),
    ("urinary pain and frequent urination", "en", "MEDIUM"),
    ("moderate back pain for 3 days", "en", "MEDIUM"),
    ("rash on arm and mild itching", "en", "MEDIUM"),
    ("sore throat and difficulty swallowing", "en", "MEDIUM"),
    ("dizziness when standing up quickly", "en", "MEDIUM"),
    ("mild headache since morning", "en", "LOW"),
    ("slight cold and runny nose", "en", "LOW"),
    ("minor muscle soreness after exercise", "en", "LOW"),
    ("a bit tired and low energy today", "en", "LOW"),
    ("mild stomach discomfort after eating", "en", "LOW"),
    ("slight eye irritation", "en", "LOW"),
    ("mild bloating and gas", "en", "LOW"),
    ("slight cough for one day", "en", "LOW"),
    ("mild ankle pain after walking", "en", "LOW"),
]

def create_sample_dataset(output_path="data/processed/urgency_labels.csv"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df = pd.DataFrame(SAMPLE_DATA, columns=["symptom_text", "language", "urgency_level"])
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} samples to {output_path}")
    print(df["urgency_level"].value_counts())
    return output_path

if __name__ == "__main__":
    path = create_sample_dataset()
    print(f"\nDataset ready at: {path}")
