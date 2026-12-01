from pathlib import Path
import os

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from transformer.engine import tokenize_text, build_attention_demo

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

app = FastAPI(
    title="Transformer GPT AI Studio API",
    description="Learning API for tokenization, self-attention, and Gemini chat.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    history: list[dict[str, str]] = Field(default_factory=list, max_length=20)


@app.get("/")
def root():
    return {"name": "Transformer GPT AI Studio API", "docs": "/docs"}


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "transformer-gpt-ai-studio"}


@app.get("/api/system/status")
def system_status():
    configured = bool(os.getenv("GEMINI_API_KEY", "").strip())
    return {
        "backend": "online",
        "gemini_configured": configured,
        "model": os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        "numpy_version": np.__version__,
    }


@app.post("/api/tokenize")
def tokenize(request: TextRequest):
    return tokenize_text(request.text)


@app.post("/api/attention")
def attention(request: TextRequest):
    tokens = tokenize_text(request.text)["tokens"]
    if not tokens:
        raise HTTPException(status_code=400, detail="Enter some text first.")
    if len(tokens) > 24:
        raise HTTPException(status_code=400, detail="Please use 24 tokens or fewer for this visualization.")
    return build_attention_demo(tokens)


@app.post("/api/chat")
def chat(request: ChatRequest):
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="Gemini is not configured yet. Add GEMINI_API_KEY to your private .env file and restart the backend.",
        )

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
        safe_history = []
        for item in request.history[-12:]:
            role = item.get("role", "")
            content = item.get("content", "")
            if role in {"user", "assistant"} and isinstance(content, str):
                safe_history.append(f"{role.upper()}: {content[:3000]}")

        prompt = (
            "You are a helpful tutor inside Transformer GPT AI Studio. "
            "Explain AI, machine learning, Transformers, and programming clearly. "
            "Use beginner-friendly steps when appropriate.\n\n"
            + ("\n".join(safe_history) + "\n" if safe_history else "")
            + f"USER: {request.message}\nASSISTANT:"
        )
        response = client.models.generate_content(model=model, contents=prompt)
        answer = getattr(response, "text", None)
        if not answer:
            raise RuntimeError("The model returned an empty response.")
        return {"reply": answer, "provider": "Google Gemini", "model": model}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Gemini request failed: {str(exc)[:300]}") from exc
