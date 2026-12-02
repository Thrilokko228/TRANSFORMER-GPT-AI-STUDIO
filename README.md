# Transformer GPT AI Studio

An interactive AI and machine-learning learning workspace built with React, Vite, FastAPI and NumPy. It teaches core concepts through inspectable diagrams and small numerical experiments.

## Learning modules

- **AI Foundations:** six lessons covering AI vs ML vs DL, learning paradigms, ML workflow, evaluation and responsible AI.
- **Artificial Intelligence:** six lessons covering search, knowledge representation, reasoning, planning, perception and limitations.
- **Python Lab:** six curated beginner examples with explanations and expected output. It does not execute arbitrary submitted code.
- **Mathematics Lab:** six foundations topics covering tensors, matrices, dot products, cosine similarity, softmax, gradients and gradient descent, alongside live NumPy calculations.
- **Machine Learning:** least-squares linear regression, two-feature logistic classification with a decision-boundary plot, and k-means clustering with scatter plots, centroids and inertia.
- **Deep Learning:** a NumPy 2-4-1 sigmoid MLP trained on XOR and a tiny CNN trained on synthetic 4×4 horizontal-vs-vertical image patterns, plus a vanilla RNN and trainable LSTM and GRU gated sequence models trained through backpropagation through time, plus a trainable compact autoencoder, plus conceptual ANN, LSTM, GRU, GAN and diffusion architecture explorers.
- **Transformer Lab:** a 14-stage processing pipeline, regex tokenizer, corpus-trained byte-level BPE tokenizer with merge trace and UTF-8 round-trip check, scaled dot-product attention, causal mask and sinusoidal positional encoding.
- **Architecture Visualizer:** encoder-only, decoder-only and encoder-decoder model flows.
- **Embeddings Lab:** corpus-based co-occurrence vectors using PPMI and truncated SVD, with cosine-similarity neighbours.
- **Generative AI Lab:** a word-level bigram baseline plus a trainable one-block character-level Tiny GPT with learned embeddings, causal attention, backpropagation and autoregressive generation. The GAN Lab trains a toy one-dimensional generator/discriminator pair; the Diffusion Lab visualizes a reproducible DDPM-style forward noising schedule and trains a tiny 1D noise-prediction MLP for toy reverse sampling. It is not an image-generation model. Tiny GPT trains from scratch per request on a small supplied corpus.
- **RAG Lab:** compare local TF-IDF retrieval with Gemini semantic embeddings, cosine ranking and Gemini-generated answers grounded in retrieved source passages; evaluate labelled retrieval with Precision@k, Recall@k, MRR and Hit Rate.
- **Persistent Vector Store:** authenticated, per-user SQLite storage for externally generated embeddings, exact cosine search, metadata and deletion; designed for small educational collections.
- **AI Agents Lab:** a deterministic safe workflow plus optional Gemini function calling. Gemini can select only the calculator, text inspector and local document retriever; the UI shows its Plan/Act/Observe/Verify trace.
- **Assessments:** 28 questions across AI, ML, DL, Transformers, embeddings, generation, RAG and agents.
- **AI Tutor:** optional Gemini-powered tutoring using a server-side API key.
- **Accounts and Learning Progress:** optional username/password accounts, PBKDF2 password hashing, signed expiring bearer sessions, and per-user SQLite progress. Existing anonymous progress is retained as guest progress.

## Important educational limits

This repository is an educational studio, not a pretrained GPT implementation.

- The Transformer attention demonstration uses deterministic random projection matrices. Its matrix calculations are real, but those weights are not learned.
- The regex tokenizer is a transparent baseline. The new byte-level BPE trainer learns merges from the current input and reconstructs the original UTF-8 text, but it is not GPT-2/tiktoken's pretrained vocabulary, pre-tokenizer or merge ranks.
- The Generative AI Lab trains a small word-level bigram model on the supplied corpus. It is not an LLM and does not have GPT capabilities.
- The Embeddings Lab uses count-based PPMI + SVD, not pretrained Word2Vec, GloVe or FastText.
- The RAG Lab offers a local TF-IDF baseline and an optional Gemini-backed semantic path using `gemini-embedding-001` plus a Gemini answer model. Semantic RAG vectors are computed per request; the separate authenticated SQLite vector store persists user-supplied embeddings for small collections, but is not a persistent FAISS/Chroma index. Source IDs are surfaced and unknown IDs are flagged, but generated claims still require human verification.
- The deterministic AI Agents Lab remains available without a provider key. Optional Gemini mode is a bounded LLM tool-calling agent limited to three local tools and three tool rounds; it is not a general autonomous agent and cannot execute arbitrary code or external side effects.
- The CNN, vanilla RNN and compact autoencoder have real numerical training tasks. Their datasets are intentionally tiny and synthetic: 4×4 image patterns, short binary sequences and correlated four-feature samples. GAN and diffusion remain conceptual architecture explainers; these labs are not general-purpose pretrained models.
- The Python Lab displays curated examples and expected outputs. Arbitrary code execution is intentionally disabled.

## Requirements

- Python 3.11+
- Node.js 20+
- Optional Gemini API key for the live tutor

## Local setup — Windows PowerShell

From the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and add your Gemini key if you want the AI Tutor:

```env
GEMINI_API_KEY=your_private_key
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_AGENT_MODEL=gemini-2.5-flash
AUTH_SECRET=replace_with_a_private_random_secret_at_least_32_characters
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173
```

Never commit `.env` or expose the key in frontend code. `AUTH_SECRET` is required to register or sign in; generate a unique random value of at least 32 characters and keep it private. Set `CORS_ORIGINS` to the exact frontend origins you trust.

Start the backend:

```powershell
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

Open a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open the Vite URL printed in the terminal (normally http://localhost:5173). The Vite development server proxies `/api` requests to FastAPI on port 8000.

## Docker Compose (optional)

Docker runs the frontend and API in separate containers and keeps SQLite data in a named volume. This requires Docker Desktop and additional disk space for images and dependencies.

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set `AUTH_SECRET` to a private random value of at least 32 characters. A Gemini key is optional. Then run:

```powershell
docker compose up --build -d
```

Open `http://localhost:8080`. Stop containers with `docker compose down`; the named data volume is retained. `docker compose down -v` deletes the stored progress and vector documents.

## GitHub Codespaces

1. Open the repository in a Codespace.
2. Start FastAPI on port 8000 from the repository root.
3. Start Vite on port 5173 from the `frontend` directory.
4. Forward both ports. Open the forwarded port 5173 URL for the UI.
5. Keep the backend port private unless you have a specific reason to expose it.

The frontend uses relative `/api` requests. In production, configure a same-origin reverse proxy from `/api` to FastAPI or explicitly configure a trusted API base URL.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Health check |
| GET | `/api/system/status` | Backend and tutor status |
| POST | `/api/tokenize` | Educational regex tokenization |
| POST | `/api/tokenize/bpe` | Train byte-level BPE merges on supplied text and return token IDs |
| POST | `/api/attention` | Numerical attention demonstration |
| POST | `/api/math` | Mathematics operations |
| POST | `/api/causal-mask` | Causal mask matrix |
| POST | `/api/positional-encoding` | Sinusoidal positional matrix |
| POST | `/api/ml/linear-regression` | Least-squares regression |
| POST | `/api/ml/logistic-regression` | Two-feature binary classification |
| POST | `/api/ml/kmeans` | K-means clustering |
| POST | `/api/deep-learning/xor` | Train the XOR MLP |
| POST | `/api/deep-learning/cnn` | Train a tiny 4×4 convolutional classifier |
| POST | `/api/deep-learning/rnn` | Train a vanilla RNN sequence classifier |
| POST | `/api/deep-learning/autoencoder` | Train a compact four-feature autoencoder |
| POST | `/api/embeddings/ppmi` | PPMI + SVD word vectors |
| POST | `/api/generative/bigram` | Bigram text sampling |
| POST | `/api/rag/retrieve` | Local TF-IDF passage retrieval |
| POST | `/api/rag/evaluate` | Evaluate source-level retrieval precision, recall, MRR and hit rate |
| POST | `/api/rag/semantic` | Gemini semantic retrieval and source-grounded answer generation |
| POST | `/api/vector-store/upsert` | Store or update an authenticated user's embedding document |
| POST | `/api/vector-store/search` | Exact cosine search over that user's stored vectors |
| POST | `/api/vector-store/delete` | Delete one of that user's vector documents |
| POST | `/api/agents/run` | Safe allowlisted tool workflow |
| GET | `/api/quiz` | Quiz question bank |
| GET / POST | `/api/progress` | Read and save lesson progress |
| POST | `/api/chat` | Optional Gemini tutor |

Interactive request schemas are available at `/docs` while FastAPI is running.

## Testing

From the repository root:

```powershell
python -m unittest discover -s tests -v
```

From `frontend`:

```powershell
npm install
npm run build
```

GitHub Actions runs the backend numerical tests and frontend production build on pull requests and pushes to `main`.

## Deployment and security

Read [Deployment Guide](docs/DEPLOYMENT.md), [Architecture](docs/ARCHITECTURE.md) and [Learning Roadmap](docs/LEARNING_ROADMAP.md).

Account registration and per-user lesson progress are now implemented. The learning/demo APIs remain public and are not a production multi-tenant service. Before exposing the app publicly, add rate limits and abuse protection (especially on login and AI endpoints), enforce HTTPS, use managed persistent database storage and backups, add monitoring, and review authorization for every private resource. Do not expose the SQLite database to the public internet.
