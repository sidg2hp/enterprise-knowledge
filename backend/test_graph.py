import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from graph import app_graph
from knowledge import DocumentStore, configure_document_store, ingest_document
from main import app


@pytest.fixture()
def store(tmp_path: Path):
    configured = DocumentStore(tmp_path / "documents.json")
    configure_document_store(configured)
    return configured


def test_ingestion_is_deterministic_and_has_stable_chunk_metadata():
    first = ingest_document("policy.md", b"# Remote Work\n\nEmployees may work remotely three days per week.")
    second = ingest_document("policy.md", b"# Remote Work\r\n\r\nEmployees may work remotely three days per week.\r\n")
    assert first["document_id"] == second["document_id"]
    assert first["content_sha256"] == second["content_sha256"]
    assert first["chunks"] == second["chunks"]
    assert first["chunks"][0]["citation"].startswith(first["document_id"] + "#chunk-")


def test_graph_retrieves_real_uploaded_content_and_citations(store):
    document = ingest_document("candidate.txt", b"Jordan has Python and LangGraph experience.")
    store.upsert(document)

    result = app_graph.invoke({"query": "Which candidate has Python experience?"})

    assert result["domain"] == "HR"
    assert result["abstained"] is False
    assert result["evidence"][0]["text"] == "Jordan has Python and LangGraph experience."
    assert result["citations"] == [result["evidence"][0]["citation"]]
    assert result["citations"][0] in result["response"]
    assert result["graph_context_status"]["local_enabled"] is True
    assert result["graph_context_status"]["local_result_count"] > 0
    assert result["graph_context"][0]["citation"] == result["evidence"][0]["citation"]

    assert store.delete(document["document_id"]) is True
    assert store.graph_search("Python") == []


def test_graph_abstains_without_matching_evidence(store):
    store.upsert(ingest_document("candidate.txt", b"Jordan has Python experience."))

    result = app_graph.invoke({"query": "What is the office parking allowance?"})

    assert result["abstained"] is True
    assert result["citations"] == []
    assert result["evidence"] == []
    assert "enough evidence" in result["response"]


def test_documents_api_upload_list_query_and_delete(store):
    client = TestClient(app)
    upload = client.post(
        "/documents",
        files={"file": ("handbook.md", b"The recruiter handbook requires structured interviews.", "text/markdown")},
    )
    assert upload.status_code == 201
    document_id = upload.json()["document_id"]

    listed = client.get("/documents")
    assert listed.status_code == 200
    assert listed.json()["documents"][0]["document_id"] == document_id

    query = client.post("/query", json={"query": "What does the recruiter handbook require?"})
    assert query.status_code == 200
    payload = query.json()
    assert payload["abstained"] is False
    assert payload["evidence"][0]["document_id"] == document_id
    assert payload["citations"] == [item["citation"] for item in payload["evidence"]]

    deleted = client.delete(f"/documents/{document_id}")
    assert deleted.status_code == 200
    assert client.get("/documents").json()["documents"] == []
    assert client.delete(f"/documents/{document_id}").status_code == 404


def test_documents_api_rejects_unsupported_files(store):
    client = TestClient(app)
    response = client.post("/documents", files={"file": ("notes.pdf", b"not supported", "application/pdf")})
    assert response.status_code == 400


def test_health_and_readiness_endpoints(store):
    client = TestClient(app)
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").json() == {"status": "ready", "document_count": 0}


def test_query_returns_quality_and_operational_metadata(store):
    store.upsert(ingest_document("engineering.md", b"All production API changes require peer review."))
    client = TestClient(app)
    response = client.post(
        "/query",
        headers={"X-Request-ID": "test-request-123"},
        json={"query": "What is required before a production API change?"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["request_id"] == "test-request-123"
    assert response.headers["X-Request-ID"] == "test-request-123"
    assert payload["generation_mode"] == "extractive"
    assert payload["retrieval"]["mode"] == "bm25"
    assert payload["graph_context"]["status"]["enabled"] is False
    assert payload["evaluation"]["citation_validity"] == 1.0


@pytest.mark.parametrize(("outcome", "mode"), [
    ("passed", "ollama"),
    ("rejected", "extractive-fallback"),
    ("invalid_inline_citations", "extractive-fallback"),
    ("unavailable", "extractive-fallback"),
])
def test_model_answers_are_gated_by_inline_citations_and_review(store, monkeypatch, outcome, mode):
    document = store.upsert(ingest_document("policy.md", b"Remote work is limited to three days."))
    citation = document["chunks"][0]["citation"]
    used_citation = "unknown#chunk-0" if outcome == "invalid_inline_citations" else citation
    days = 30 if outcome == "rejected" else 3
    draft = f"Remote work is limited to {days} days [{used_citation}]."
    reviewed = []

    def generate(self, messages, *, json_output=False):
        if not json_output:
            return draft
        reviewed.append(json.loads(messages[1]["content"]))
        if outcome == "unavailable":
            return '{"grounded":"yes"}'
        return json.dumps({"grounded": outcome == "passed", "citations_accurate": outcome == "passed"})

    monkeypatch.setenv("OLLAMA_BASE_URL", "http://example.invalid")
    monkeypatch.setattr("llm.OllamaChatAdapter.generate", generate)
    result = TestClient(app).post("/query", json={"query": "What is the remote work policy?"}).json()

    assert result["generation_mode"] == mode
    assert result["evaluation"]["draft_review"]["status"] == outcome
    assert result["citations"] == [citation]
    assert "30 days" not in result["response"]
    assert "unknown#chunk-0" not in result["response"]
    if outcome == "invalid_inline_citations":
        assert reviewed == []
    else:
        assert reviewed[0]["sources"] == {citation: "Remote work is limited to three days."}
