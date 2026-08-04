from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import uuid
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dialogue_manager import DialogueManager

app = FastAPI(
    title="Medical Symptom Triage API",
    description="Bilingual (Telugu + English) symptom triage chatbot. NOT a substitute for medical advice.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

dialogue = DialogueManager()


class StartRequest(BaseModel):
    language: Optional[str] = "en"


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    session_id: str
    response: str
    urgency: Optional[str]
    confidence: Optional[float]
    state: str


@app.get("/")
async def root():
    return {
        "name": "Medical Triage Chatbot API",
        "status": "running",
        "disclaimer": "This API is for educational purposes only. Not a substitute for medical advice.",
    }


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/start", response_model=ChatResponse)
async def start_session(req: StartRequest):
    """Create a new session and return the greeting message."""
    session_id = dialogue.create_session()
    session = dialogue.get_session(session_id)
    session["language"] = req.language or "en"
    greeting = dialogue.start_greeting(session_id)
    return ChatResponse(
        session_id=session_id,
        response=greeting,
        urgency=None,
        confidence=None,
        state="GREETING",
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """Process a user message and return the bot response."""
    if not req.message or not req.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    result = dialogue.process(req.session_id, req.message)
    return ChatResponse(
        session_id=req.session_id,
        response=result["response"],
        urgency=result.get("urgency"),
        confidence=result.get("confidence"),
        state=result.get("state", "COLLECTING"),
    )


@app.get("/session/{session_id}")
async def get_session(session_id: str):
    """Get the current session state and history."""
    session = dialogue.get_session(session_id)
    return {
        "session_id": session_id,
        "state": session["state"],
        "language": session["language"],
        "symptoms_found": session["symptoms"],
        "urgency_result": session["urgency_result"],
        "message_count": len(session["history"]),
    }


@app.delete("/session/{session_id}")
async def reset_session(session_id: str):
    """Reset a session to start fresh."""
    if session_id in dialogue.sessions:
        del dialogue.sessions[session_id]
    return {"message": "Session cleared."}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)