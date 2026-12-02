from pathlib import Path
import os
import sqlite3

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from transformer.engine import (
    tokenize_text, build_attention_demo, math_calculation,
    causal_mask, sinusoidal_positions, fit_linear_regression, train_xor_network, build_ppmi_embeddings, generate_bigram_text, retrieve_rag_context, run_safe_agent,
)

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
DB_PATH = ROOT / "learning_progress.sqlite3"

app = FastAPI(
    title="Transformer GPT AI Studio API",
    description="Educational API for numerical Transformer demonstrations and AI tutoring.",
    version="2.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def db():
    connection = sqlite3.connect(DB_PATH)
    connection.execute("""CREATE TABLE IF NOT EXISTS progress (
        lesson_id TEXT PRIMARY KEY,
        completed INTEGER NOT NULL DEFAULT 0,
        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )""")
    return connection


class TextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)


class AttentionRequest(TextRequest):
    causal: bool = True


class MathRequest(BaseModel):
    operation: str
    values: list
    second: list | None = None


class MaskRequest(BaseModel):
    sequence_length: int = Field(ge=1, le=64)


class PositionRequest(BaseModel):
    sequence_length: int = Field(ge=1, le=64)
    dimension: int = Field(ge=2, le=128)


class RegressionRequest(BaseModel):
    x: list[float] = Field(min_length=2, max_length=100)
    y: list[float] = Field(min_length=2, max_length=100)


class AgentRequest(BaseModel):
    task: str = Field(min_length=1, max_length=500)
    tool: str = Field(default="auto", pattern="^(auto|calculator|text_inspector|knowledge_retriever)$")
    expression: str = Field(default="", max_length=120)
    text: str = Field(default="", max_length=5000)
    documents: str = Field(default="", max_length=12000)
    query: str = Field(default="", max_length=1000)


class RagRequest(BaseModel):
    documents: str = Field(min_length=10, max_length=12000)
    query: str = Field(min_length=1, max_length=1000)
    chunk_size: int = Field(default=40, ge=10, le=120)
    top_k: int = Field(default=3, ge=1, le=5)


class GenerationRequest(BaseModel):
    corpus: str = Field(min_length=8, max_length=5000)
    prompt: str = Field(min_length=1, max_length=300)
    max_tokens: int = Field(default=20, ge=1, le=50)
    temperature: float = Field(default=1.0, ge=0.1, le=2.5)
    top_k: int = Field(default=5, ge=1, le=20)
    top_p: float = Field(default=0.9, ge=0.1, le=1.0)
    seed: int = Field(default=42, ge=0, le=1000000)


class EmbeddingRequest(BaseModel):
    text: str = Field(min_length=4, max_length=5000)
    window_size: int = Field(default=2, ge=1, le=4)
    dimension: int = Field(default=8, ge=2, le=16)
    focus_word: str | None = Field(default=None, max_length=40)


class XorTrainingRequest(BaseModel):
    epochs: int = Field(default=3000, ge=100, le=10000)
    learning_rate: float = Field(default=0.8, ge=0.01, le=5.0)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    history: list[dict[str, str]] = Field(default_factory=list, max_length=20)
    level: str = Field(default="beginner", pattern="^(beginner|intermediate|advanced)$")


class ProgressRequest(BaseModel):
    lesson_id: str = Field(min_length=1, max_length=120)
    completed: bool


@app.get("/")
def root():
    return {"name": "Transformer GPT AI Studio API", "docs": "/docs"}


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "transformer-gpt-ai-studio"}


@app.get("/api/system/status")
def system_status():
    return {
        "backend": "online",
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        "model": os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        "numpy_version": np.__version__,
        "progress_storage": "sqlite",
    }


@app.post("/api/tokenize")
def tokenize(request: TextRequest):
    return tokenize_text(request.text)


@app.post("/api/attention")
def attention(request: AttentionRequest):
    tokens = tokenize_text(request.text)["tokens"]
    if not tokens:
        raise HTTPException(status_code=400, detail="Enter some text first.")
    try:
        return build_attention_demo(tokens, request.causal)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/math")
def calculate_math(request: MathRequest):
    try:
        return math_calculation(request.operation, request.values, request.second)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/causal-mask")
def get_causal_mask(request: MaskRequest):
    return {"sequence_length": request.sequence_length, "mask": causal_mask(request.sequence_length)}


@app.post("/api/positional-encoding")
def get_positional_encoding(request: PositionRequest):
    return {
        "sequence_length": request.sequence_length,
        "dimension": request.dimension,
        "encoding": sinusoidal_positions(request.sequence_length, request.dimension),
        "note": "Original Transformer-style sinusoidal demonstration. Modern architectures may use learned positions or RoPE.",
    }


@app.post("/api/ml/linear-regression")
def linear_regression(request: RegressionRequest):
    try:
        return fit_linear_regression(request.x, request.y)
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/deep-learning/xor")
def train_xor(request: XorTrainingRequest):
    try:
        return train_xor_network(request.epochs, request.learning_rate)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/embeddings/ppmi")
def ppmi_embeddings(request: EmbeddingRequest):
    try:
        return build_ppmi_embeddings(request.text, request.window_size, request.dimension, request.focus_word)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/generative/bigram")
def generate_bigram(request: GenerationRequest):
    try:
        return generate_bigram_text(request.corpus, request.prompt, request.max_tokens, request.temperature, request.top_k, request.top_p, request.seed)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/rag/retrieve")
def rag_retrieve(request: RagRequest):
    try:
        return retrieve_rag_context(request.documents, request.query, request.chunk_size, request.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/agents/run")
def run_agent(request: AgentRequest):
    try:
        return run_safe_agent(request.task, request.tool, request.expression, request.text, request.documents, request.query)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/quiz")
def get_quiz():
    return {
        "questions": [
            {"id": "q1", "question": "What does tokenization do?", "options": ["Converts text into tokens", "Trains a neural network", "Stores model weights", "Calculates gradients"], "answer": 0, "explanation": "Tokenization splits input text into units that a model can map to token IDs."},
            {"id": "q2", "question": "Why does decoder-only GPT use a causal mask?", "options": ["To reduce vocabulary size", "To prevent looking at future tokens", "To normalize embeddings", "To remove punctuation"], "answer": 1, "explanation": "Causal masking ensures each position can use only itself and earlier positions."},
            {"id": "q3", "question": "What is the role of softmax in attention?", "options": ["Convert scores into normalized weights", "Create token IDs", "Train the tokenizer", "Increase sequence length"], "answer": 0, "explanation": "Softmax converts each row of attention scores into non-negative weights that sum to one."}
        ]
    }


@app.get("/api/progress")
def get_progress():
    connection = db()
    rows = connection.execute("SELECT lesson_id, completed, updated_at FROM progress ORDER BY updated_at DESC").fetchall()
    connection.close()
    items = [{"lesson_id": row[0], "completed": bool(row[1]), "updated_at": row[2]} for row in rows]
    completed = sum(item["completed"] for item in items)
    return {"items": items, "completed_count": completed, "tracked_count": len(items)}


@app.post("/api/progress")
def save_progress(request: ProgressRequest):
    connection = db()
    connection.execute(
        "INSERT INTO progress (lesson_id, completed, updated_at) VALUES (?, ?, CURRENT_TIMESTAMP) "
        "ON CONFLICT(lesson_id) DO UPDATE SET completed=excluded.completed, updated_at=CURRENT_TIMESTAMP",
        (request.lesson_id, int(request.completed)),
    )
    connection.commit()
    connection.close()
    return {"lesson_id": request.lesson_id, "completed": request.completed}


@app.post("/api/chat")
def chat(request: ChatRequest):
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="Gemini is not configured. Add GEMINI_API_KEY to your private .env file and restart the backend.",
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
                safe_history.append(role.upper() + ": " + content[:3000])
        system = (
            "You are the professor-style AI tutor inside Transformer GPT AI Studio. "
            "Answer the user's actual question first. Use clear English at the requested "
            "learning level (" + request.level + "). Explain unfamiliar terms, connect ideas, "
            "and use formulas or Python only when helpful. Never claim an educational demo "
            "is a trained production model. Be accurate and state uncertainty."
        )
        prompt = system + "\n\n" + "\n".join(safe_history) + "\nUSER: " + request.message
        response = client.models.generate_content(model=model, contents=prompt)
        answer = getattr(response, "text", None)
        if not answer:
            raise RuntimeError("The model returned an empty response.")
        return {"reply": answer, "provider": "Google Gemini", "model": model}
    except HTTPException:
        raise
    except Exception as exc:
        # Do not return provider internals, credentials, or stack traces to the browser.
        raise HTTPException(status_code=502, detail="Gemini request failed. Check the model name, API quota, network, and backend logs.") from exc
