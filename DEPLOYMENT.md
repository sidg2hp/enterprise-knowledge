# Public demo

Production: https://knowwise-sidg.vercel.app

Vercel Services routes `/api/*` to `backend/deployment.py`, and the remaining requests to the Next.js frontend. This free demo uses the actual LangGraph workflow, BM25, local GraphRAG and extractive answers. It does not require an LLM key, hosted vector database, Neo4j or Ollama. Hobby usage quotas apply.

Visitors begin with clearly fictional sample documents. TXT/Markdown uploads are stored in that visitor's browser localStorage and sent with each query. Each request creates its own temporary document store, which is discarded afterward. There is no shared mutable public corpus. This is a bounded demo, not an authenticated enterprise workspace. Limits: 10 sources, 64 KiB per source, 200 KiB combined corpus.

The original persistent FastAPI entrypoint remains available for local/server deployments. The frontend uses same-origin `/api` by default; `NEXT_PUBLIC_API_URL` selects an external persistent backend when needed.

## Verification

- `cd frontend && npm ci && npm run build`
- With backend runtime and test dependencies installed: `python -m pytest -q backend` (27 tests, including concurrent request isolation).
- `GET /api/documents` returns the sample corpus. `POST /api/query` accepts `{ "query": "...", "documents": [{ "filename": "policy.md", "text": "..." }] }` and returns cited evidence, abstention and evaluation metadata.

GitHub pushes to the production branch deploy through the connected Vercel project `knowwise-sidg`. Manual deployment: `npx vercel --prod --yes --project knowwise-sidg`.
## Interface

The research-terminal interface keeps the composer and source library together. Inline citations open the original document in a reader, with evidence passages displayed below each answer. Source previews, file filtering, upload/removal, copying answers and restoring samples are functional. Cmd/Ctrl+K focuses the composer; Cmd/Ctrl+Enter submits a question. The source inspector supports Escape and focus return. The layout adapts to narrow screens and respects reduced motion.
The research terminal uses a compact navigation rail, a file index and a persistent source inspector. Desktop readers can keep the answer and its original document side by side. Excerpt/file views control source browsing. On phones, the inspector fills the screen and closing it restores focus. Print brief provides a dedicated paper layout that omits navigation and input controls.

## Interactive source atlas

The atlas maps the current browser corpus. A connection represents at least one shared non-boilerplate keyword, computed transparently from document text with set overlap. Selecting a node reveals an excerpt and shared language; Read original source opens the persistent inspector. Map/Files views and keyboard-accessible source buttons support exploration without inventing semantic scores. Query citations mark their source nodes. The underlying retrieval and inference APIs are unchanged.
