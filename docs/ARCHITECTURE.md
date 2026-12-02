# Architecture

## System overview

```text
Browser
  └── React + Vite frontend
        ├── Learning pages and interactive SVG visualizations
        └── Relative /api requests
              └── FastAPI backend
                    ├── Pydantic request validation
                    ├── NumPy educational engines
                    ├── Allowlisted agent tools
                    ├── Optional Gemini tutor (server-side key)
                    └── SQLite lesson progress
```

## Frontend

- Entry point: `frontend/src/App.jsx`
- Styles: `frontend/src/style.css`
- Development server: Vite on port 5173
- During development, Vite proxies `/api` to FastAPI on port 8000.
- Interactive results are derived from API responses; the frontend does not hold model-provider secrets.

## Backend

- API application: `backend/main.py`
- Numerical engine: `transformer/engine.py`
- Request models validate array sizes, dimensions, epochs, sampling settings and other user input.
- Numerical demonstrations use NumPy and deterministic random seeds where repeatability matters.
- The Gemini key is read from the backend environment and must never be committed.

## Educational engines

| Module | Implementation | Boundary |
|---|---|---|
| Tokenizer | Regex baseline plus corpus-trained byte-level BPE merge algorithm | Not GPT-2/tiktoken pretrained vocabulary, pre-tokenizer or merge ranks |
| Attention | QKᵀ / √d, softmax and weighted values | Seeded random demo projections, not trained weights |
| Linear regression | NumPy least squares | One feature |
| Logistic regression | Standardized two-feature sigmoid classifier, binary cross-entropy and gradient descent | Binary classification |
| K-means | K-means++ initialization and Lloyd updates | Two-dimensional points |
| Deep learning | Sigmoid MLP trained with backpropagation on XOR; 4-filter 2×2 CNN trained on synthetic 4×4 image patterns; vanilla tanh RNN trained with backpropagation through time on binary sequences; sigmoid encoder/decoder autoencoder trained with reconstruction loss | Tiny teaching networks; CNN is a two-class synthetic task |
| Embeddings | Co-occurrence, PPMI and truncated SVD | Count-based vectors, not Word2Vec/GloVe |
| Generative AI | Corpus-trained word-level bigram model | Not an LLM |
| RAG | TF-IDF baseline plus Gemini `gemini-embedding-001` semantic cosine retrieval and Gemini answer generation with source IDs | Semantic request embeddings are transient; generated source claims still require verification |
| Retrieval evaluation | Labelled source-level Precision@k, Recall@k, MRR and Hit Rate | Single-query educational metrics; meaningful conclusions require a representative labelled test set |
| Vector store | Authenticated per-user SQLite document/vector records and exact cosine search | Small-collection educational index; not FAISS/Chroma and not optimized for large-scale approximate search |
| Agents | Safe calculator, text inspector and supplied-document retrieval | Deterministic tool simulator, not autonomous LLM agent |

## Accounts and progress storage

- `backend/auth.py` uses PBKDF2-HMAC-SHA256 with a unique random salt per password and constant-time digest comparison.
- Sessions are signed HMAC-SHA256 bearer tokens with a seven-day expiry. `AUTH_SECRET` must be a private random value of at least 32 characters; the server fails closed for account operations when it is absent or too short.
- Usernames are unique case-insensitively. Passwords are never stored in plaintext.
- `user_progress` scopes lesson completion by authenticated user ID. Existing rows from the original `progress` table are migrated to the `guest` scope so anonymous progress is preserved.

## Tiny GPT training flow

1. Build a character vocabulary from the submitted corpus.
2. Create learned token embeddings and positional embeddings.
3. Run one causal self-attention head with a triangular future-token mask.
4. Apply a residual connection and a tanh feed-forward network.
5. Project through tied token embeddings to next-character probabilities.
6. Train next-character prediction with cross-entropy, manual backpropagation, gradient clipping and Adam.
7. Generate autoregressively using temperature and top-k sampling.

The model is deliberately small and trained from scratch per request. It demonstrates learned Transformer weights and causal generation, not the scale or quality of a pretrained GPT.

## Semantic RAG flow

1. Split supplied paragraphs into overlapping, source-labelled chunks.
2. Generate 768-dimensional document vectors with `gemini-embedding-001` using `RETRIEVAL_DOCUMENT`.
3. Generate a query vector using `RETRIEVAL_QUERY`.
4. Rank vectors with cosine similarity and select the requested top-k passages.
5. Send only the selected, source-labelled passages to the configured Gemini generation model. The prompt treats document text as untrusted data and requires citations.
6. Return answer, retrieved source passages, detected citation IDs and unknown citation IDs.

Semantic RAG vectors are currently computed per request. The separate authenticated SQLite vector-store API can persist user-supplied vectors for small learning collections; it performs exact scans and is not a substitute for FAISS/Chroma at scale.
- SQLite remains local to the backend instance; multi-instance deployment requires shared persistent database infrastructure and backups.

## Security boundaries

- The agent calculator evaluates only a restricted arithmetic AST. It does not use Python `eval`.
- The agent simulator has no shell, arbitrary Python, filesystem or network tool.
- The Python Lab displays curated code and expected output; it does not run user-submitted code.
- Gemini credentials stay server-side.
- CORS defaults to the local Vite origins and can be configured with a comma-separated `CORS_ORIGINS` list.
- Authentication currently protects account and progress identity only; learning endpoints remain publicly accessible. Add rate limiting, abuse controls, HTTPS, shared persistent storage and a full authorization review before public multi-user deployment.
