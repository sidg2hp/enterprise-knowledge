# Knowwise — Enterprise Knowledge Assistant

[![CI](https://github.com/sidg2hp/enterprise-knowledge/actions/workflows/ci.yml/badge.svg)](https://github.com/sidg2hp/enterprise-knowledge/actions/workflows/ci.yml)
[![Repository](https://img.shields.io/badge/repository-GitHub-181717?logo=github)](https://github.com/sidg2hp/enterprise-knowledge)

**[Live demo](https://knowwise-sidg.vercel.app)**

Knowwise is an evidence-first internal knowledge assistant. A user indexes a
UTF-8 text or Markdown document, asks a question, and receives a deterministic
retrieval result with inspectable passages and stable citation IDs. The
application is intentionally small enough to run offline and explain in an
engineering interview.

## Current project status

| Area | Current status |
| --- | --- |
| Local application | Working end-to-end vertical slice |
| Supported ingestion | UTF-8 `.txt`, `.md`, and `.markdown` |
| Retrieval | BM25, FAISS, and Neo4j GraphRAG in Compose. Bare Python defaults to BM25 and the local graph. |
| Answer behavior | Extractive by default. Optional Ollama synthesis with semantic review and inline citation checks. |
| Automated checks | Backend pytest plus frontend lint, typecheck, and build |
| Public deployment | [Live demo](https://knowwise-sidg.vercel.app) on Vercel with a browser-owned corpus |

## What is implemented

- FastAPI API for document upload, listing, deletion, health, readiness, and
  querying.
- Transaction review workspace at `/finance` with CSV validation, duplicate
  detection, and a rolling account-and-currency baseline for amount anomalies.
- Deterministic normalization, SHA-256 content metadata, paragraph-aware
  chunking, and stable `document_id#chunk-N` citations.
- A persisted, atomic JSON document store and a lexical retriever that works
  without API keys or network access.
- A real BM25 implementation plus citation-linked local GraphRAG retrieval;
  optional vector retrieval uses FAISS when
  installed, with a deterministic hash-vector fallback for offline CI.
- Optional Ollama embeddings and chat synthesis with an evidence-only prompt;
  the extractive answer path remains the safe fallback.
- LangGraph routes queries to HR, policy, precedent, finance, engineering, or
  general specialists. Specialists prefer relevant passages from domain-matched
  filenames and give the answer model domain-specific guidance.
- A deterministic local graph index that extracts entities and relations from
  chunks, traverses up to two hops, and returns graph paths tied to source
  citations. Neo4j traverses up to two relationships over the same graph and
  contributes citation-linked matches to the final ranking. Source text and
  document IDs are resolved from the current document store.
- Explicit abstention when no indexed passage matches a query.
- Deterministic evaluation for Recall@k, MRR@k, citation validity,
  groundedness proxy, and abstention accuracy. When Ollama drafts an answer,
  a separate model call checks claim support and citation placement. Rejected
  drafts fall back to cited excerpts.
- Request-correlated JSON event logging that records metadata and hashes but
  never logs document or query text.
- Next.js workspace UI with real document loading, upload states, answer
  states, source cards, expandable evidence passages, and failure states.
- Docker Compose with a persisted data volume, backend health checks, CORS
  configuration, and `npm ci`/pinned backend dependencies.
- GitHub Actions CI for backend tests and frontend lint, typecheck, and build.

## Honest scope and trade-offs

The assistant supports UTF-8 text and Markdown. Without a model, FAISS indexes
deterministic hash embeddings, which encode token overlap. Configure an Ollama
embedding model for semantic retrieval. The offline evaluation reports lexical
overlap and citation resolution. Optional model review provides a separate
assessment of claim support.

## Architecture

```mermaid
flowchart TD
  U[User] --> F[Next.js workspace]
  F -->|upload| A[FastAPI]
  F -->|query| A
  A --> I[Normalize + chunk]
  I --> S[(Atomic JSON store)]
  A --> G[LangGraph]
  G --> D{Six-domain router}
  D --> L[Domain specialist]
  L --> R[Rank fusion]
  S --> R
  B[BM25 and FAISS] --> R
  I --> N[(Local graph)]
  N --> R
  N --> X[(Neo4j)]
  X --> R
  R --> V[Source passages]
  V --> O[Answer draft]
  O --> C[Citation and groundedness review]
  C --> F
```

## Prerequisites

- Docker Engine with Compose, or
- The Python version pinned in `backend/.python-version` and Node.js 24.x for the frontend.

No API keys are required for the tested local flow.

## Run with Docker Compose

```bash
cp .env.example .env
# Set NEO4J_PASSWORD in .env to a unique, randomly generated password.
docker compose up --build
```

Open:

- UI: <http://localhost:3000>
- API docs: <http://localhost:8000/docs>
- Health: <http://localhost:8000/healthz>
- Readiness: <http://localhost:8000/readyz>

Uploaded documents persist in the `knowledge_data` named volume. To reset the
demo data, run `docker compose down -v` and start again. The API is the only
service exposed besides the UI; no unused database port is published.

For a non-local deployment, set `NEXT_PUBLIC_API_URL` to the public backend
origin before building the frontend and set `CORS_ORIGINS` to the exact UI
origin. Do not commit secrets or put secrets in `NEXT_PUBLIC_*` variables.

### Retrieval and model configuration

Compose starts Neo4j and waits for its database health check. The backend uses
BM25, FAISS, and Neo4j by default. It reprojects existing documents at startup
and uses the local graph if Neo4j becomes unavailable. On an existing Neo4j
volume, set `NEO4J_PASSWORD` to the password already configured there.

To enable model embeddings and answer generation, run Ollama separately, pull
the configured embedding and chat models, and set `OLLAMA_BASE_URL` to an
address reachable from the backend. Docker Desktop can reach host Ollama at
`http://host.docker.internal:11434`. Set `OLLAMA_JUDGE_MODEL` to use a different
review model. It defaults to the configured chat model. The query API reports
the review outcome under `evaluation.draft_review`.

## Run locally

### Backend

```bash
cd backend
python -m venv .venv
# Windows PowerShell
.venv\Scripts\python.exe -m pip install -r requirements.lock
.venv\Scripts\python.exe -m uvicorn main:app --reload
# macOS/Linux: use .venv/bin/python instead
```

### Frontend

In a second terminal:

```bash
cd frontend
npm ci
npm run dev
```

The frontend reads `NEXT_PUBLIC_API_URL` at build time and defaults to
`http://localhost:8000`.

## Test and build

The repository has one reproducible test entry point:

```bash
make test
```

It runs the offline backend pytest suite, frontend ESLint, and TypeScript
typechecking. To verify the production frontend build:

```bash
make build
```

To run the versioned retrieval/grounding fixture and print measured metrics:

```bash
make evaluate
```

The current small fixture reports Recall@5, MRR@5, citation validity,
groundedness proxy, and abstention accuracy. These are regression signals, not
claims about production performance.

Backend tests cover deterministic ingestion, stable chunk metadata, real
retrieval, citation integrity, abstention, upload/list/delete API behavior,
invalid uploads, and health/readiness endpoints.

## Transaction review

Open `/finance` and run the synthetic sample, or upload a de-identified UTF-8
CSV with `transaction_id`, `account_id`, `timestamp`, `amount`, and `currency`.
The API analyzes up to 5,000 records and 256 KiB per batch. It checks required
fields, IDs, timestamps with explicit offsets, positive decimal amounts, and
the shape of currency codes. Results identify CSV lines and omit raw IDs.
The transaction CSV is processed in the request and is not added to the
knowledge store.

For each account and currency, transactions are ordered by timestamp, with CSV
order breaking ties. Scoring starts after five records and uses up to 30 prior
amounts. The threshold is the greater of three times the median or the median
plus six median absolute deviations. The report separates flagged transactions,
records with insufficient history, and rejected records. Flags are candidates
for review and carry no fraud classification.

The sample and analysis endpoints are `GET /finance/sample` and
`POST /finance/analyze` (multipart field `file`). The public demo uses
the same endpoints under `/api`.

## API quick start

```bash
curl -F "file=@samples/handbook.md" http://localhost:8000/documents
curl http://localhost:8000/documents
curl -H "Content-Type: application/json" \
  -d '{"query":"What does the handbook require?"}' \
  http://localhost:8000/query
curl -X DELETE http://localhost:8000/documents/DOCUMENT_ID
```

The query response includes `response`, `domain`, `abstained`, `citations`,
and `evidence`. Every citation returned by the workflow must resolve to an
evidence item in the same response.

## Project layout

```text
backend/
  main.py             FastAPI routes and operational endpoints
  graph.py            LangGraph workflow and citation validation
  graph_adapter.py    parameterized Neo4j traversal
  retrieval.py        BM25, vector, FAISS, and Ollama embedding adapters
  llm.py              Ollama answer drafting and semantic review
  knowledge.py        ingestion, chunking, persistence, retrieval
  evaluation.py       deterministic quality metrics
  evaluate.py         versioned offline evaluation runner
  observability.py    request-safe structured event logging
  test_graph.py       API and answer review tests
  test_graph_domains.py  specialist routing and evidence tests
frontend/src/app/
  page.tsx            workspace UI and API integration
  globals.css         responsive visual system
docker-compose.yml    reproducible local stack
Makefile              single test/build entry points
```

## Security and production limitations

Uploaded files are untrusted input and are currently limited to 5 MiB UTF-8
text. The demo has no authentication or workspace ACLs, so it must not be
used with confidential documents on a public deployment. Before production,
add identity-aware document ownership, retrieval-time authorization filters,
rate limits, structured request IDs, audit logging that avoids document text,
and a managed persistence/index layer with backups.

## Roadmap

1. Add PDF extraction with page-aware metadata and expand the fixture corpus.
2. Benchmark BM25, FAISS/vector, and hybrid retrieval on 50–100 reviewed
   questions, publishing Recall@k/MRR@k comparisons.
3. Add authentication, workspace isolation, upload quotas, and prompt/
   document-injection tests.
4. Add a production persistence and indexing layer.
