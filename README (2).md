# Symptom Triage Assistant (English & Telugu)

A bilingual chatbot that asks about your symptoms and estimates how urgent they are: **emergency, see a doctor today, or monitor at home**. Built with a Python backend and a Streamlit chat interface.

> ⚠️ **Disclaimer:** Educational project. It is NOT medical advice or a diagnosis. Always consult a qualified doctor. In an emergency call 108.

> 📸 Add a screenshot or GIF here: `![Demo](screenshots/demo.png)`

## Features
- Chat in **English or Telugu** (automatic language detection)
- **Symptom extraction** from free text
- **Guided follow-up questions** (for example fever severity and duration) using a dialogue state flow: greeting → collecting → follow-up → result
- **Urgency classification** with colour-coded results: HIGH, MEDIUM, LOW, plus a SAFETY response with helpline information
- Confidence score shown with the result
- Session-based conversations and a "New chat" button

## Architecture
```
Streamlit UI (app.py)  ──HTTP──▶  Backend API (main.py, port 8000)
                                    ├── src/dialogue_manager.py     conversation states and follow-ups
                                    ├── src/symptom_extractor.py    symptom detection
                                    ├── src/urgency_classifier.py   urgency level
                                    ├── src/language_detect.py      English/Telugu detection
                                    └── src/knowledge_base.py       symptom knowledge
```
<!-- Check each file's role and correct the descriptions above if needed. -->

## Tech stack
Python · Streamlit · Requests · [FastAPI/Uvicorn — confirm from main.py]

## Getting started
```bash
git clone https://github.com/jayaditya-27/AI-Medical-Report-Summarizer.git
cd AI-Medical-Report-Summarizer
pip install -r requirements.txt
```
Start the backend, then the UI in a second terminal:
```bash
uvicorn main:app --port 8000     # confirm the command from main.py
streamlit run app.py
```
Open http://localhost:8501.

## Limitations
- Rule/ML-based triage for learning purposes; not clinically validated
- Limited symptom coverage

## Author
Racharla Jayaditya · [LinkedIn](https://www.linkedin.com/in/jayaditya-racharla-848482451/) · [GitHub](https://github.com/jayaditya-27)
