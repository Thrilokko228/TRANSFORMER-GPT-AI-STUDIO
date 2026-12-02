# Deployment Guide

## Current status

The repository has a verified local development workflow and GitHub Actions checks for backend tests and the frontend production build. No public production deployment is configured or claimed by this guide.

## Local development

1. Install Python 3.11+ and Node.js 20+.
2. Create and activate a virtual environment at the repository root.
3. Install backend dependencies with `python -m pip install -r requirements.txt`.
4. Copy `.env.example` to `.env`; add a Gemini key only if enabling Gemini features.
5. Generate a unique `AUTH_SECRET` of at least 32 random characters. Keep it private.
6. Start FastAPI: `python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000`.
7. In another terminal, run `cd frontend`, `npm install`, then `npm run dev`.
8. Open the Vite URL, normally `http://localhost:5173`.

## Docker Compose deployment

The repository includes `Dockerfile.backend`, `Dockerfile.frontend`, `docker-compose.yml` and `deploy/nginx.conf`. The frontend container serves the built React application and proxies `/api` to FastAPI. The backend stores SQLite at `/data/learning_progress.sqlite3` in the persistent `studio_data` volume.

1. Copy `.env.example` to `.env`.
2. Set a private random `AUTH_SECRET` of at least 32 characters. Gemini credentials are optional.
3. Run `docker compose up --build -d`.
4. Open `http://localhost:8080`.
5. Use `docker compose down` to stop; the named volume remains. Do not run `docker compose down -v` unless you intend to delete all persisted progress and vector documents.

The compose file is a self-hosting baseline, not a managed public deployment. Put it behind HTTPS and configure edge rate limiting, backups, monitoring and secret management before exposing it to the internet. Docker image builds require additional disk space; use Codespaces if the local machine is storage-constrained.

## GitHub Codespaces

- Run the backend and frontend in separate terminals.
- Forward ports 8000 and 5173.
- Open the forwarded Vite URL.
- Keep port 8000 private unless external API access is explicitly required.
- Store provider credentials in Codespaces secrets or a private environment file, never in source code.

## Production topology

```text
HTTPS reverse proxy / web host
  ├── /             → built React static assets (frontend/dist)
  └── /api/*        → FastAPI service (backend.main:app)
                           ├── persistent storage for SQLite or managed DB
                           └── server-side environment secrets
```

The frontend currently uses relative `/api` URLs. Configure a same-origin reverse proxy, or introduce an explicit trusted API base URL before deploying the frontend and backend on different origins.

## Security status and limitations

The application includes PBKDF2 password hashing, signed expiring bearer tokens, and per-user progress records. These controls do not make the application production-hardened.

- Learning and numerical-demo endpoints are intentionally public. Account identity currently scopes progress; it does not provide authorization for private documents or user-owned model resources.
- Gemini tutor and semantic RAG endpoints can incur provider charges. Configure provider quotas and enforce upstream per-user quotas before public exposure.
- Use HTTPS, secure secret storage, managed persistent database storage and tested backups.
- Configure exact CORS origins. Do not trust arbitrary forwarded-IP headers; configure trusted proxy handling at the deployment layer.
- Add distributed rate limits at the reverse proxy or API gateway; process-local controls cannot protect multiple workers or instances.
- Add monitoring, structured logs, alerting, abuse review and incident procedures.
- Keep arbitrary Python execution disabled unless a separate hardened sandbox is built.
- Run dependency and vulnerability scanning and keep dependencies patched.

## Deployment smoke checks

1. `GET /api/health` returns an OK status.
2. `GET /api/system/status` reports backend status without exposing secrets.
3. The frontend loads and can call `POST /api/math`.
4. Registration, login, session expiry and per-user progress isolation work.
5. Numerical labs, Tiny GPT, BPE, local RAG, deterministic safe-agent and Gemini tool-agent requests return validated responses, and labelled RAG evaluation reports its metrics.
6. Authenticated vector-store upsert, search, delete and cross-user isolation work correctly.
7. Gemini tutor and semantic RAG report unavailable when no key is configured.
8. Lesson completion and vector documents survive a backend restart when persistent storage is configured.
9. Rate limits are enforced at the edge and monitoring receives application errors.
