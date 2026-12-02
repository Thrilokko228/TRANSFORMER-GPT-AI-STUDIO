# Deployment Guide

## Current status

The repository has a verified local development workflow and GitHub Actions checks for backend numerical tests and the frontend production build. No public production deployment is configured or claimed by this guide.

## Local development

1. Install Python 3.11+ and Node.js 20+.
2. Create and activate a virtual environment at the repository root.
3. Install backend dependencies with `python -m pip install -r requirements.txt`.
4. Copy `.env.example` to `.env`; add `GEMINI_API_KEY` only if enabling the tutor.
5. Start FastAPI: `python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload`.
6. In another terminal, run `cd frontend`, `npm install`, then `npm run dev`.
7. Open the Vite URL, normally `http://localhost:5173`.

## GitHub Codespaces

- Run the backend and frontend in separate terminals.
- Forward ports 8000 and 5173.
- Open the forwarded Vite URL.
- Keep port 8000 private unless external API access is explicitly required.
- Store provider credentials in Codespaces secrets or a private environment file, never in source code.

## Production topology

Recommended topology:

```text
HTTPS reverse proxy / web host
  ├── /             → built React static assets (frontend/dist)
  └── /api/*        → FastAPI service (backend.main:app)
                           ├── persistent storage for SQLite
                           └── server-side environment secrets
```

The frontend currently uses relative `/api` URLs. Configure a same-origin reverse proxy, or introduce an explicit trusted API base URL before deploying the frontend and backend on different origins.

## Required production hardening

Do not expose the current demo API publicly without completing these items:

- Add authentication and authorization to progress, tutor and agent endpoints.
- Restrict CORS to the exact frontend origin.
- Enforce request-size limits, rate limits and per-user quotas.
- Use HTTPS and secure secret storage.
- Store SQLite on persistent storage and schedule backups, or migrate to a managed database for multi-user use.
- Add structured logs, error monitoring and health checks.
- Review provider usage, costs and quotas for Gemini.
- Add abuse protection for tutor and generation endpoints.
- Keep Python arbitrary-code execution disabled unless a separate hardened sandbox is built.
- Verify that the host supports persistent writable storage for `learning_progress.sqlite3`.

## Deployment smoke checks

After a deployment, verify:

1. `GET /api/health` returns an OK status.
2. `GET /api/system/status` reports the backend status.
3. The frontend loads and can call a small API endpoint such as `POST /api/math`.
4. Linear regression, k-means, XOR training, embeddings, generation, RAG and agent requests return validated responses.
5. Lesson completion survives a backend restart when persistent storage is configured.
6. The tutor reports unavailable when no Gemini key is configured, without leaking secret values.
