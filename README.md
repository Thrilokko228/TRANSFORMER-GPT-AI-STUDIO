# Transformer GPT AI Studio

An interactive AI/ML learning workspace built with React, Vite, FastAPI and NumPy. The current implementation focuses on real educational calculations and an honest learning roadmap.

## Implemented now

- Responsive learning dashboard and navigation.
- Six-lesson Artificial Intelligence concepts course covering search, knowledge representation, reasoning, planning and perception.\n- Deep Learning architecture explorer covering ANN/MLP, CNN, RNN, LSTM, GRU, autoencoders, GANs and diffusion, alongside the trained XOR network experiment.\n- Six-lesson AI Foundations course covering AI/ML/DL, learning paradigms, workflow, evaluation and responsible AI, with saved lesson completion.
- Connected 14-stage Transformer learning pipeline with selectable stages.
- Educational regex tokenizer with token IDs and vocabulary (not GPT BPE).
- Reproducible numerical scaled dot-product attention: Q, K, V, scores, softmax weights and output.
- Optional causal mask in the attention calculation.
- NumPy Mathematics Lab: softmax, dot product, cosine similarity, transpose and matrix multiplication.
- Python Lab: six curated beginner examples for variables, lists, dictionaries, functions, conditions and exception handling, with expected outputs (no arbitrary code execution).
- Expanded assessment bank with 18 questions across AI, ML, DL, Transformers, embeddings, generation, RAG and agents.
- Interactive AI Agents Lab: a bounded tool-calling workflow with auto tool selection, safe arithmetic, text inspection, supplied-document retrieval and an inspectable Plan/Act/Observe/Verify trace.
- Interactive RAG Lab: split supplied knowledge text into chunks, rank passages with TF-IDF cosine similarity, and assemble a grounded context pack for a downstream generator.
- Interactive Generative AI Lab: train a tiny word-level bigram language model on a supplied corpus and inspect autoregressive sampling with temperature, top-k and top-p controls.
- Interactive Embeddings Lab: build corpus-based word vectors using co-occurrence counts, PPMI and truncated SVD; inspect vectors and cosine-similarity neighbors.
- Interactive Deep Learning Lab: a deterministic 2-4-1 sigmoid MLP trained on XOR with NumPy backpropagation, configurable epochs and learning rate, loss curve, activations and predictions.
- Interactive Machine Learning Lab: fit one-feature linear regression and run k-means clustering with centroid plots, cluster labels and inertia history.\n- Interactive Machine Learning Lab: one-feature linear regression fitted with NumPy least squares, prediction table, residuals, MAE, MSE, R² and fitted-line plot.
- Causal mask generator and sinusoidal positional-encoding API.
- GPT / BERT / encoder-decoder architecture comparison.
- Gemini tutor API with conversation context and beginner/intermediate/advanced level.
- Quiz scoring with answer explanations.
- SQLite-backed lesson completion tracking.
- Explicit not-implemented labels for modules that do not yet have real functionality.

## Important educational limits

The project does **not** contain pretrained GPT weights and does not perform real GPT text generation. The attention engine uses seeded random demonstration projections: its matrix operations are real and reproducible, but the weights are not learned. The tokenizer is a regex teaching example, not GPT's BPE tokenizer.

The Python Lab is intentionally not enabled. Secure arbitrary Python execution requires an isolated sandbox with process, memory, time, filesystem and network restrictions. Do not run submitted code directly inside the FastAPI process.

The Machine Learning, Deep Learning, Embeddings, RAG and AI Agents modules are roadmap items until their actual experiments are implemented. They are not represented as completed features.

## Requirements

- Python 3.11+
- Node.js 20+ recommended
- A Google AI Studio API key only if you want to use the live AI Tutor. Provider quotas and availability can change.

## Backend setup

From the repository root:

### Windows PowerShell

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
~~~

Edit .env and set GEMINI_API_KEY. Keep .env private and never commit it.

Start FastAPI:

~~~powershell
python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
~~~

Health endpoint: http://127.0.0.1:8000/api/health  
API documentation: http://127.0.0.1:8000/docs

## Frontend setup

Open a second terminal:

~~~powershell
cd frontend
npm install
npm run dev
~~~

Vite uses a proxy for /api requests to the backend on port 8000. In GitHub Codespaces, forward ports 5173 and 8000; the frontend calls relative API routes, not a hardcoded browser localhost URL.

Production build:

~~~powershell
npm run build
~~~

## Numerical API examples

- POST /api/tokenize — JSON body: {"text": "hello, Transformer!"}
- POST /api/attention — JSON body: {"text": "the animal was tired", "causal": true}
- POST /api/math — JSON body: {"operation": "softmax", "values": [2, 1, 0.1]}
- POST /api/causal-mask — JSON body: {"sequence_length": 5}
- POST /api/positional-encoding — JSON body: {"sequence_length": 4, "dimension": 8}
- POST /api/ml/linear-regression — JSON body: {"x": [1, 2, 3], "y": [2, 4, 6]}
- GET /api/quiz
- GET /api/progress, POST /api/progress

Progress is stored in learning_progress.sqlite3 beside the backend. It is local to the machine/container running FastAPI.

## Testing

Run the lightweight engine tests from the repository root:

~~~powershell
python -m unittest discover -s tests -v
~~~

Run the frontend production build from frontend:

~~~powershell
npm run build
~~~

## Security

- Keep GEMINI_API_KEY in the backend .env only.
- Do not expose the database port.
- Do not execute arbitrary user code in the FastAPI process.
- Use HTTPS and appropriate authentication before deploying this as a multi-user service.
- CORS is permissive for the learning/demo setup; restrict origins before public production deployment.
