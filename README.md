# Transformer GPT AI Studio

An educational, full-stack AI studio for learning how Transformers and GPT-style language models work.

## What is included

- **Gemini-powered AI chat** through a FastAPI backend. Your API key stays on your machine in a private `.env` file.
- **Tokenizer Lab** to inspect simple word/punctuation tokens and token IDs.
- **Attention Visualizer** to explore a small, deterministic self-attention example.
- **Transformer learning notes** covering tokenization, embeddings, positional information, self-attention, and next-token prediction.
- **React + Vite** frontend and **FastAPI** backend.

> Educational note: the NumPy attention demo uses randomly initialized illustrative vectors. It is not a trained GPT model and its output is not a meaningful language prediction. Gemini chat uses the hosted Gemini API when a valid key is configured.

## Project structure

```
backend/
  main.py
transformer/
  engine.py
frontend/
  index.html
  package.json
  src/
    main.jsx
    App.jsx
    style.css
.env.example
.gitignore
requirements.txt
```

## 1. Backend setup (Python 3.11+)

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and add your Gemini API key:

```env
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

Get a key from [Google AI Studio](https://aistudio.google.com/apikey). API usage and billing are separate from a ChatGPT subscription; check the provider's current quota and pricing.

Start the backend from the project root:

```powershell
uvicorn backend.main:app --reload
```

Backend health: http://127.0.0.1:8000/api/health  
API docs: http://127.0.0.1:8000/docs

## 2. Frontend setup

Open a second PowerShell terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open the local URL printed by Vite (usually http://localhost:5173).

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Backend status |
| POST | `/api/tokenize` | Tokenize text |
| POST | `/api/attention` | Generate an illustrative attention matrix |
| POST | `/api/chat` | Send a prompt to Gemini |

## Security

- Never commit `.env` or paste API keys into frontend code.
- `.gitignore` excludes local secrets, virtual environments, dependencies, and generated files.
- The frontend calls the backend; the backend calls Gemini.

## Learning roadmap

1. Tokens and token IDs
2. Embeddings and positional encoding
3. Query, Key, and Value vectors
4. Scaled dot-product self-attention
5. Multi-head attention and feed-forward layers
6. Decoder-only Transformer and causal masking
7. Training objectives and next-token generation

This repository is a learning foundation. A real GPT requires a trained tokenizer, large training corpus, optimized model implementation, and substantial compute.
