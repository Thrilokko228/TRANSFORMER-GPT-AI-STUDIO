from pathlib import Path
import os
import sqlite3
import threading
import time
import uuid

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.auth import hash_password, verify_password, issue_token, read_token, valid_username
from transformer.semantic_rag import answer_with_semantic_rag
from transformer.bpe import train_byte_bpe
from transformer.tiny_gpt import train_tiny_gpt
from transformer.vector_store import upsert_document, search_documents, delete_document
from transformer.rag_evaluation import evaluate_retrieval
from transformer.cnn_lab import train_tiny_cnn
from transformer.rnn_lab import train_tiny_rnn
from transformer.lstm_lab import train_tiny_lstm
from transformer.gru_lab import train_tiny_gru
from transformer.diffusion_lab import diffuse_forward, train_toy_diffusion
from transformer.gan_lab import train_toy_gan
from transformer.autoencoder_lab import train_tiny_autoencoder
from transformer.gemini_agent import run_gemini_tool_agent

from transformer.engine import (
    tokenize_text, build_attention_demo, math_calculation,
    causal_mask, sinusoidal_positions, fit_linear_regression, train_xor_network, build_ppmi_embeddings, generate_bigram_text, retrieve_rag_context, run_safe_agent, kmeans_clustering, fit_logistic_regression,
)

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
DB_PATH = Path(os.getenv("DATABASE_PATH", str(ROOT / "learning_progress.sqlite3")))
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="Transformer GPT AI Studio API",
    description="Educational API for numerical Transformer demonstrations and AI tutoring.",
    version="2.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if origin.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Process-local abuse guard. Production deployments also need distributed edge limits.
_RATE_WINDOW_SECONDS = 60.0
_RATE_LIMITS = {"auth": 10, "provider": 8, "default": 120}
_RATE_EVENTS: dict[tuple[str, str], list[float]] = {}
_RATE_LOCK = threading.Lock()


@app.middleware("http")
async def request_safety_guard(request, call_next):
    from starlette.responses import JSONResponse
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > 256 * 1024:
                return JSONResponse(status_code=413, content={"detail": "Request body exceeds the 256 KB limit."})
        except ValueError:
            return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header."})

    path = request.url.path
    category = "auth" if path.startswith("/api/auth/") else (
        "provider" if path in {"/api/chat", "/api/rag/semantic", "/api/generative/tiny-gpt", "/api/agents/gemini-run"} else "default"
    )
    client_host = request.client.host if request.client else "unknown"
    key = (category, client_host)
    now = time.monotonic()
    with _RATE_LOCK:
        recent = [stamp for stamp in _RATE_EVENTS.get(key, []) if now - stamp < _RATE_WINDOW_SECONDS]
        if len(recent) >= _RATE_LIMITS[category]:
            _RATE_EVENTS[key] = recent
            retry_after = max(1, int(_RATE_WINDOW_SECONDS - (now - recent[0])))
            return JSONResponse(
                status_code=429,
                content={"detail": "Too many requests. Please wait and try again."},
                headers={"Retry-After": str(retry_after)},
            )
        recent.append(now)
        _RATE_EVENTS[key] = recent
        if len(_RATE_EVENTS) > 5000:
            for old_key, stamps in list(_RATE_EVENTS.items()):
                if not stamps or now - stamps[-1] >= _RATE_WINDOW_SECONDS:
                    _RATE_EVENTS.pop(old_key, None)
    return await call_next(request)


def db():
    connection = sqlite3.connect(DB_PATH)
    connection.execute("""CREATE TABLE IF NOT EXISTS progress (
        lesson_id TEXT PRIMARY KEY,
        completed INTEGER NOT NULL DEFAULT 0,
        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )""")
    connection.execute("""CREATE TABLE IF NOT EXISTS users (
        id TEXT PRIMARY KEY, username TEXT NOT NULL UNIQUE COLLATE NOCASE,
        password_hash TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    )""")
    connection.execute("""CREATE TABLE IF NOT EXISTS user_progress (
        user_id TEXT NOT NULL, lesson_id TEXT NOT NULL,
        completed INTEGER NOT NULL DEFAULT 0, updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        PRIMARY KEY (user_id, lesson_id)
    )""")
    connection.execute("""INSERT OR IGNORE INTO user_progress (user_id, lesson_id, completed, updated_at)
        SELECT 'guest', lesson_id, completed, updated_at FROM progress""")
    connection.commit()
    return connection


class BPERequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    vocab_size: int = Field(default=300, ge=257, le=512)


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


class LogisticRegressionRequest(BaseModel):
    features: list[list[float]] = Field(min_length=4, max_length=100)
    labels: list[int] = Field(min_length=4, max_length=100)
    epochs: int = Field(default=3000, ge=100, le=10000)
    learning_rate: float = Field(default=0.3, ge=0.01, le=2.0)


class KMeansRequest(BaseModel):
    points: list[list[float]] = Field(min_length=4, max_length=100)
    k: int = Field(default=3, ge=2, le=6)
    max_iterations: int = Field(default=50, ge=1, le=100)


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


class SemanticRagRequest(BaseModel):
    documents: str = Field(min_length=10, max_length=12000)
    query: str = Field(min_length=1, max_length=1000)
    chunk_size: int = Field(default=40, ge=10, le=120)
    top_k: int = Field(default=3, ge=1, le=5)

class RAGEvaluationRequest(BaseModel):
    documents: str = Field(min_length=10, max_length=12000)
    query: str = Field(min_length=1, max_length=1000)
    relevant_sources: list[int] = Field(min_length=1, max_length=20)
    chunk_size: int = Field(default=40, ge=10, le=120)
    top_k: int = Field(default=5, ge=1, le=5)


class TinyGPTRequest(BaseModel):
    corpus: str = Field(min_length=30, max_length=4000)
    prompt: str = Field(min_length=1, max_length=80)
    training_steps: int = Field(default=200, ge=20, le=500)
    context_length: int = Field(default=16, ge=4, le=32)
    dimension: int = Field(default=16, ge=4, le=24)
    hidden_size: int = Field(default=32, ge=8, le=64)
    max_new_tokens: int = Field(default=40, ge=1, le=100)
    temperature: float = Field(default=0.8, ge=0.1, le=2.0)
    top_k: int = Field(default=5, ge=1, le=20)
    seed: int = Field(default=42, ge=0, le=1000000)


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

class CNNTrainingRequest(BaseModel):
    images: list[list[list[float]]] = Field(min_length=4, max_length=128)
    labels: list[int] = Field(min_length=4, max_length=128)
    epochs: int = Field(default=1200, ge=100, le=3000)
    learning_rate: float = Field(default=0.08, ge=0.001, le=0.5)
    seed: int = Field(default=42, ge=0, le=1000000)

class RNNTrainingRequest(BaseModel):
    sequences: list[list[list[float]]] = Field(min_length=4, max_length=128)
    labels: list[int] = Field(min_length=4, max_length=128)
    epochs: int = Field(default=4000, ge=100, le=5000)
    learning_rate: float = Field(default=0.1, ge=0.001, le=0.5)
    hidden_size: int = Field(default=8, ge=2, le=32)
    seed: int = Field(default=42, ge=0, le=1000000)

class LSTMTrainingRequest(BaseModel):
    sequences: list[list[list[float]]] = Field(min_length=4, max_length=128)
    labels: list[int] = Field(min_length=4, max_length=128)
    epochs: int = Field(default=3000, ge=100, le=5000)
    learning_rate: float = Field(default=0.08, ge=0.001, le=0.5)
    hidden_size: int = Field(default=8, ge=2, le=32)
    seed: int = Field(default=42, ge=0, le=1000000)


class GRUTrainingRequest(BaseModel):
    sequences: list[list[list[float]]] = Field(min_length=4, max_length=128)
    labels: list[int] = Field(min_length=4, max_length=128)
    epochs: int = Field(default=3000, ge=100, le=5000)
    learning_rate: float = Field(default=0.08, ge=0.001, le=0.5)
    hidden_size: int = Field(default=8, ge=2, le=32)
    seed: int = Field(default=42, ge=0, le=1000000)


class DiffusionTrainRequest(BaseModel):
    steps: int = Field(default=3000, ge=500, le=10000)
    timesteps: int = Field(default=12, ge=4, le=30)
    batch_size: int = Field(default=64, ge=16, le=256)
    learning_rate: float = Field(default=0.01, ge=0.0001, le=0.05)
    seed: int = Field(default=42, ge=0, le=1000000)


class GANTrainingRequest(BaseModel):
    steps: int = Field(default=2000, ge=100, le=5000)
    batch_size: int = Field(default=64, ge=8, le=256)
    learning_rate: float = Field(default=0.005, ge=0.0001, le=0.05)
    seed: int = Field(default=42, ge=0, le=1000000)


class DiffusionForwardRequest(BaseModel):
    samples: list[float] = Field(min_length=4, max_length=32)
    timesteps: int = Field(default=12, ge=2, le=50)
    beta_start: float = Field(default=0.0001, gt=0, lt=1)
    beta_end: float = Field(default=0.02, gt=0, lt=1)
    seed: int = Field(default=42, ge=0, le=1000000)


class AutoencoderTrainingRequest(BaseModel):
    samples: list[list[float]] = Field(min_length=4, max_length=128)
    epochs: int = Field(default=5000, ge=100, le=5000)
    learning_rate: float = Field(default=1.0, ge=0.001, le=2.0)
    latent_size: int = Field(default=2, ge=1, le=3)
    seed: int = Field(default=42, ge=0, le=1000000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=8000)
    history: list[dict[str, str]] = Field(default_factory=list, max_length=20)
    level: str = Field(default="beginner", pattern="^(beginner|intermediate|advanced)$")


class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=30, pattern=r"^[a-zA-Z0-9_.-]+$")
    password: str = Field(min_length=10, max_length=128)
class LoginRequest(BaseModel):
    username: str = Field(min_length=3, max_length=30)
    password: str = Field(min_length=1, max_length=128)
bearer = HTTPBearer(auto_error=False)
def authenticated_user(credentials: HTTPAuthorizationCredentials | None = Depends(bearer)):
    if credentials is None: return None
    try: user_id = read_token(credentials.credentials)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=401, detail="Your session is invalid or expired. Please sign in again.") from exc
    connection = db()
    row = connection.execute("SELECT id, username FROM users WHERE id = ?", (user_id,)).fetchone()
    connection.close()
    if row is None: raise HTTPException(status_code=401, detail="This account no longer exists. Please sign in again.")
    return {"id": row[0], "username": row[1]}
class ProgressRequest(BaseModel):
    lesson_id: str = Field(min_length=1, max_length=120)
    completed: bool

class VectorUpsertRequest(BaseModel):
    document_id: str = Field(min_length=1, max_length=120)
    text: str = Field(min_length=1, max_length=12000)
    vector: list[float] = Field(min_length=2, max_length=768)
    metadata: dict = Field(default_factory=dict)


class VectorSearchRequest(BaseModel):
    vector: list[float] = Field(min_length=2, max_length=768)
    top_k: int = Field(default=5, ge=1, le=10)


class VectorDeleteRequest(BaseModel):
    document_id: str = Field(min_length=1, max_length=120)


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
        "semantic_rag_enabled": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        "model": os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        "numpy_version": np.__version__,
        "progress_storage": "sqlite",
    }


@app.post("/api/tokenize")
def tokenize(request: TextRequest):
    return tokenize_text(request.text)


@app.post("/api/tokenize/bpe")
def tokenize_bpe(request: BPERequest):
    try:
        return train_byte_bpe(request.text, request.vocab_size)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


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


@app.post("/api/deep-learning/cnn")
def train_cnn(request: CNNTrainingRequest):
    try:
        return train_tiny_cnn(
            request.images, request.labels, request.epochs, request.learning_rate, request.seed
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/deep-learning/rnn")
def train_rnn(request: RNNTrainingRequest):
    try:
        return train_tiny_rnn(
            request.sequences, request.labels, request.epochs,
            request.learning_rate, request.hidden_size, request.seed
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/deep-learning/lstm")
def train_lstm(request: LSTMTrainingRequest):
    try:
        return train_tiny_lstm(
            request.sequences, request.labels, request.epochs,
            request.learning_rate, request.hidden_size, request.seed
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/deep-learning/gru")
def train_gru(request: GRUTrainingRequest):
    try:
        return train_tiny_gru(
            request.sequences, request.labels, request.epochs,
            request.learning_rate, request.hidden_size, request.seed
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/generative/diffusion-train")
def train_diffusion(request: DiffusionTrainRequest):
    try:
        return train_toy_diffusion(
            request.steps, request.timesteps, request.batch_size,
            request.learning_rate, request.seed
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/generative/toy-gan")
def train_gan(request: GANTrainingRequest):
    try:
        return train_toy_gan(
            request.steps, request.batch_size, request.learning_rate, request.seed
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/generative/diffusion-forward")
def diffusion_forward(request: DiffusionForwardRequest):
    try:
        return diffuse_forward(
            request.samples, request.timesteps, request.beta_start,
            request.beta_end, request.seed
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/deep-learning/autoencoder")
def train_autoencoder(request: AutoencoderTrainingRequest):
    try:
        return train_tiny_autoencoder(
            request.samples, request.epochs, request.learning_rate,
            request.latent_size, request.seed
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/embeddings/ppmi")
def ppmi_embeddings(request: EmbeddingRequest):
    try:
        return build_ppmi_embeddings(request.text, request.window_size, request.dimension, request.focus_word)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/generative/tiny-gpt")
def generate_tiny_gpt(request: TinyGPTRequest):
    try:
        return train_tiny_gpt(
            request.corpus, request.prompt, request.training_steps,
            request.context_length, request.dimension, request.hidden_size,
            request.max_new_tokens, request.temperature, request.top_k, request.seed
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/generative/bigram")
def generate_bigram(request: GenerationRequest):
    try:
        return generate_bigram_text(request.corpus, request.prompt, request.max_tokens, request.temperature, request.top_k, request.top_p, request.seed)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/rag/semantic")
def rag_semantic(request: SemanticRagRequest):
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(status_code=503, detail="Semantic RAG requires GEMINI_API_KEY in the backend environment.")
    model = os.getenv("GEMINI_RAG_MODEL", os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"))
    try:
        return answer_with_semantic_rag(
            request.documents, request.query, request.chunk_size, request.top_k, api_key, model
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Semantic RAG failed. Check the Gemini model, API quota, network and backend logs.") from exc


@app.post("/api/rag/evaluate")
def rag_evaluate(request: RAGEvaluationRequest):
    try:
        return evaluate_retrieval(
            request.documents, request.query, request.relevant_sources,
            request.chunk_size, request.top_k
        )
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


@app.post("/api/agents/gemini-run")
def run_gemini_agent(request: AgentRequest):
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(status_code=503, detail="Gemini agent mode requires GEMINI_API_KEY in the backend environment.")
    model = os.getenv("GEMINI_AGENT_MODEL", "gemini-2.5-flash")
    try:
        context_parts = []
        if request.expression:
            context_parts.append("Arithmetic expression: " + request.expression)
        if request.text:
            context_parts.append("Text to inspect:\n" + request.text)
        if request.documents:
            context_parts.append("Knowledge documents:\n" + request.documents)
        if request.query:
            context_parts.append("Knowledge search query: " + request.query)
        return run_gemini_tool_agent(request.task, api_key, model, context="\n\n".join(context_parts))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail="Gemini agent failed. Check the configured model, API quota, network and backend logs.") from exc


@app.post("/api/ml/kmeans")
def run_kmeans(request: KMeansRequest):
    try:
        return kmeans_clustering(request.points, request.k, request.max_iterations)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/ml/logistic-regression")
def logistic_regression(request: LogisticRegressionRequest):
    try:
        return fit_logistic_regression(request.features, request.labels, request.epochs, request.learning_rate)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/quiz")
def get_quiz():
    return {
        "questions": [
            {"id": "q1", "question": "What does tokenization do?", "options": ["Converts text into tokens", "Trains a neural network", "Stores model weights", "Calculates gradients"], "answer": 0, "explanation": "Tokenization splits input text into units that a model can map to token IDs."},
            {"id": "q2", "question": "Why does decoder-only GPT use a causal mask?", "options": ["To reduce vocabulary size", "To prevent looking at future tokens", "To normalize embeddings", "To remove punctuation"], "answer": 1, "explanation": "Causal masking ensures each position can use only itself and earlier positions."},
            {"id": "q3", "question": "What is the role of softmax in attention?", "options": ["Convert scores into normalized weights", "Create token IDs", "Train the tokenizer", "Increase sequence length"], "answer": 0, "explanation": "Softmax converts each row of attention scores into non-negative weights that sum to one."},
            {"id": "q4", "question": "Which statement describes the relationship between AI, ML and DL?", "options": ["AI is inside DL", "DL is a subset of ML, which is a subset of AI", "ML and AI are unrelated", "All three mean exactly the same thing"], "answer": 1, "explanation": "Deep Learning is a subset of Machine Learning, which is one approach within Artificial Intelligence."},
            {"id": "q5", "question": "What does supervised learning require during training?", "options": ["Only rewards", "Unlabelled clusters", "Inputs paired with target labels", "No data"], "answer": 2, "explanation": "Supervised examples include inputs and the expected target output."},
            {"id": "q6", "question": "Which task is an example of unsupervised learning?", "options": ["Grouping customers by behaviour without labels", "Predicting a labelled exam score", "Classifying labelled images", "Learning from a reward signal"], "answer": 0, "explanation": "Clustering discovers structure in data without supplied target labels."},
            {"id": "q7", "question": "What is overfitting?", "options": ["The model is too simple", "The model memorizes training patterns and generalizes poorly", "The dataset has no features", "The optimizer has no learning rate"], "answer": 1, "explanation": "Overfitting occurs when training performance is strong but unseen-data performance is weak."},
            {"id": "q8", "question": "Which metric is commonly used for regression error?", "options": ["BLEU only", "MAE", "Accuracy only", "Confusion matrix"], "answer": 1, "explanation": "Mean Absolute Error measures the average absolute difference between predictions and targets."},
            {"id": "q9", "question": "What does backpropagation calculate?", "options": ["Tokenizer vocabulary", "Gradients of the loss with respect to model parameters", "The number of documents", "A causal mask"], "answer": 1, "explanation": "Backpropagation applies the chain rule to calculate gradients used by an optimizer."},
            {"id": "q10", "question": "Why do neural networks use nonlinear activation functions?", "options": ["To make stacked layers capable of learning nonlinear mappings", "To remove all parameters", "To sort input tokens", "To guarantee perfect accuracy"], "answer": 0, "explanation": "Without nonlinearities, a stack of linear layers is still equivalent to one linear transformation."},
            {"id": "q11", "question": "What is a word embedding?", "options": ["A punctuation rule", "A dense numeric vector representing a token", "A database password", "A training label"], "answer": 1, "explanation": "Embeddings map discrete tokens to vectors that can encode useful relationships."},
            {"id": "q12", "question": "What does PPMI stand for?", "options": ["Positive Pointwise Mutual Information", "Position-Preserving Model Input", "Pretrained Parameter Matrix Index", "Probabilistic Prompt Model Interface"], "answer": 0, "explanation": "PPMI weights co-occurrence counts by how much a pair occurs more often than expected under independence."},
            {"id": "q13", "question": "What does increasing temperature generally do during sampling?", "options": ["Makes the distribution flatter and sampling less deterministic", "Always chooses the top token", "Removes the vocabulary", "Changes model architecture"], "answer": 0, "explanation": "Higher temperature softens probability differences; lower temperature sharpens them."},
            {"id": "q14", "question": "What does top-k sampling do?", "options": ["Keeps only the k most likely next-token candidates", "Chooses k training documents", "Adds k Transformer layers", "Sets the learning rate"], "answer": 0, "explanation": "Top-k restricts sampling to the k highest-probability tokens."},
            {"id": "q15", "question": "What is the retrieval step in RAG responsible for?", "options": ["Finding relevant passages from a knowledge collection", "Training the tokenizer", "Replacing the language model", "Deleting source documents"], "answer": 0, "explanation": "The retriever selects relevant chunks and supplies them as context to a generator."},
            {"id": "q16", "question": "Why should an agent use an allowlist of tools?", "options": ["To allow every command", "To restrict actions to approved capabilities", "To disable verification", "To hide tool results"], "answer": 1, "explanation": "An allowlist limits the agent to known, authorized operations and reduces the attack surface."},
            {"id": "q17", "question": "What problem does positional information address in a Transformer?", "options": ["Representing token order", "Encrypting the vocabulary", "Calculating MAE", "Removing attention"], "answer": 0, "explanation": "Self-attention alone does not inherently encode sequence order; positional information supplies it."},
            {"id": "q18", "question": "In scaled dot-product attention, what is divided by the square root of the key dimension?", "options": ["The query-key dot-product scores", "The token IDs", "The vocabulary size", "The final generated text"], "answer": 0, "explanation": "Scaling query-key scores by sqrt(d_k) helps keep their magnitude controlled before softmax."},
            {"id": "q19", "question": "What does least-squares linear regression minimize?", "options": ["The number of input features", "The sum of squared residuals", "The number of training rows", "The vocabulary size"], "answer": 1, "explanation": "Least squares chooses parameters that minimize the sum of squared differences between observed and predicted targets."},
            {"id": "q20", "question": "In K-means, how is a centroid updated?", "options": ["Choose the most frequent label", "Take the mean of points assigned to that cluster", "Select the point with the largest loss", "Randomly change every coordinate"], "answer": 1, "explanation": "The standard K-means update replaces each centroid with the mean of its assigned data points."},
            {"id": "q21", "question": "What is a key property of a convolutional neural network (CNN)?", "options": ["It uses local filters to detect spatial patterns", "It can only process passwords", "It has no trainable parameters", "It always uses causal attention"], "answer": 0, "explanation": "Convolutional filters scan local regions and can learn spatial features such as edges or textures."},
            {"id": "q22", "question": "What does the hidden state in a recurrent neural network (RNN) help represent?", "options": ["Only the final vocabulary", "Information accumulated from sequence inputs", "The database schema", "A matrix transpose"], "answer": 1, "explanation": "An RNN updates a hidden state at each time step, carrying information from earlier sequence elements."},
            {"id": "q23", "question": "What is the bottleneck in an autoencoder used for?", "options": ["Storing raw training labels", "Learning a compact latent representation", "Increasing image resolution only", "Removing the decoder"], "answer": 1, "explanation": "The encoder maps inputs to a compact latent code and the decoder learns to reconstruct the input from it."},
            {"id": "q24", "question": "Which update is the basic gradient-descent rule?", "options": ["w ← w + learning_rate × gradient", "w ← w − learning_rate × gradient", "w ← gradient / dataset size only", "w ← random integer"], "answer": 1, "explanation": "Gradient descent moves parameters opposite the gradient to reduce the objective locally."},
            {"id": "q25", "question": "How is the dot product of two equal-length vectors calculated?", "options": ["Add all vector lengths", "Multiply corresponding entries and sum them", "Sort both vectors", "Divide the first vector by the second"], "answer": 1, "explanation": "The dot product is the sum of pairwise component products."},
            {"id": "q26", "question": "What does byte-pair encoding (BPE) learn from a training corpus?", "options": ["Frequent adjacent symbol merges", "Neural-network gradients", "Image convolution kernels", "Document relevance labels"], "answer": 0, "explanation": "BPE repeatedly merges frequent adjacent token pairs to build a subword vocabulary."},
            {"id": "q27", "question": "What does cosine similarity primarily compare?", "options": ["Vector direction", "Array storage size", "The number of matrix rows", "The training duration"], "answer": 0, "explanation": "Cosine similarity measures the angle-based alignment between non-zero vectors, independent of their magnitudes."},
            {"id": "q28", "question": "Why should a final test set remain separate during model selection?", "options": ["To make training slower", "To estimate performance on unseen data without tuning to it", "To increase the number of features", "To replace validation data"], "answer": 1, "explanation": "Repeatedly tuning against the test set leaks information and makes its final score optimistic."},
        ]
    }


@app.post("/api/auth/register")
def register(request: RegisterRequest):
    if not valid_username(request.username):
        raise HTTPException(status_code=422, detail="Username must be 3-30 characters: letters, numbers, dot, underscore or hyphen.")
    try:
        password_hash = hash_password(request.password)
        issue_token("configuration-check")
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    user_id = uuid.uuid4().hex
    connection = db()
    try:
        connection.execute("INSERT INTO users (id, username, password_hash) VALUES (?, ?, ?)", (user_id, request.username, password_hash))
        connection.commit()
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail="That username is already registered.") from exc
    finally: connection.close()
    return {"access_token": issue_token(user_id), "token_type":"bearer", "user":{"id":user_id,"username":request.username}}

@app.post("/api/auth/login")
def login(request: LoginRequest):
    connection = db()
    row = connection.execute("SELECT id, username, password_hash FROM users WHERE username = ? COLLATE NOCASE", (request.username,)).fetchone()
    connection.close()
    if row is None or not verify_password(request.password, row[2]):
        raise HTTPException(status_code=401, detail="Incorrect username or password.")
    try: token = issue_token(row[0])
    except RuntimeError as exc: raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"access_token":token,"token_type":"bearer","user":{"id":row[0],"username":row[1]}}

@app.get("/api/auth/me")
def auth_me(user=Depends(authenticated_user)):
    return {"authenticated":user is not None,"user":user}

@app.get("/api/progress")
def get_progress(user=Depends(authenticated_user)):
    connection = db()
    user_id = user["id"] if user else "guest"
    rows = connection.execute("SELECT lesson_id, completed, updated_at FROM user_progress WHERE user_id = ? ORDER BY updated_at DESC", (user_id,)).fetchall()
    connection.close()
    items = [{"lesson_id": row[0], "completed": bool(row[1]), "updated_at": row[2]} for row in rows]
    completed = sum(item["completed"] for item in items)
    return {"items": items, "completed_count": completed, "tracked_count": len(items)}


@app.post("/api/progress")
def save_progress(request: ProgressRequest, user=Depends(authenticated_user)):
    connection = db()
    connection.execute(
        "INSERT INTO user_progress (user_id, lesson_id, completed, updated_at) VALUES (?, ?, ?, CURRENT_TIMESTAMP) "
        "ON CONFLICT(user_id, lesson_id) DO UPDATE SET completed=excluded.completed, updated_at=CURRENT_TIMESTAMP",
        (user["id"] if user else "guest", request.lesson_id, int(request.completed)),
    )
    connection.commit()
    connection.close()
    return {"lesson_id": request.lesson_id, "completed": request.completed}


@app.post("/api/vector-store/upsert")
def vector_store_upsert(request: VectorUpsertRequest, user=Depends(authenticated_user)):
    if user is None:
        raise HTTPException(status_code=401, detail="Sign in to store private vector documents.")
    try:
        return upsert_document(DB_PATH, user["id"], request.document_id, request.text, request.vector, request.metadata)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/vector-store/search")
def vector_store_search(request: VectorSearchRequest, user=Depends(authenticated_user)):
    if user is None:
        raise HTTPException(status_code=401, detail="Sign in to search your private vector documents.")
    try:
        return search_documents(DB_PATH, user["id"], request.vector, request.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/vector-store/delete")
def vector_store_delete(request: VectorDeleteRequest, user=Depends(authenticated_user)):
    if user is None:
        raise HTTPException(status_code=401, detail="Sign in to delete your private vector documents.")
    return delete_document(DB_PATH, user["id"], request.document_id)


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
