from __future__ import annotations

import json
import os
from pathlib import Path

import httpx
import pytest

from graph_rag import (
    GraphRAGIndex,
    Neo4jGraphWriter,
    UPSERT_RELATION_CYPHER,
    extract_entities,
    extract_relations,
)
from graph import app_graph
from graph_adapter import Neo4jConfig, Neo4jGraphAdapter
from knowledge import DocumentStore, ingest_document
from retrieval import HybridRetriever


def _document() -> dict:
    return ingest_document(
        "platform.md",
        b"# Platform Apollo\n\nAlice uses Python and reports to Bob.\n\nBob supports Platform Apollo.",
    )


def test_entity_and_relation_extraction_is_deterministic():
    text = "Alice uses Python and reports to Bob."
    first_entities = extract_entities(text)
    second_entities = extract_entities(text)
    assert first_entities == second_entities
    names = {item["name"] for item in first_entities}
    assert {"Alice", "Python", "Bob"}.issubset(names)

    relations = extract_relations(text, first_entities)
    relation_types = {item["relation_type"] for item in relations}
    assert {"uses", "reports_to"}.issubset(relation_types)
    assert all(item["relation_id"].startswith("relation_") for item in relations)


def test_graph_persists_atomically_and_reloads(tmp_path: Path):
    path = tmp_path / "nested" / "graph.json"
    graph = GraphRAGIndex(path)
    document = _document()
    graph.index_document(document)

    assert path.exists()
    persisted = json.loads(path.read_text(encoding="utf-8"))
    assert persisted["schema_version"] == 1
    assert document["document_id"] in persisted["documents"]
    assert persisted["chunks"]
    assert GraphRAGIndex(path).status()["document_count"] == 1


def test_query_retrieval_returns_paths_context_and_citations(tmp_path: Path):
    graph = GraphRAGIndex(tmp_path / "graph.json")
    document = _document()
    graph.index_document(document)

    result = graph.retrieve("Who reports to Bob and uses Python?")

    assert result["paths"]
    assert result["contexts"]
    assert result["citations"]
    assert set(result["citations"]) == {chunk["citation"] for chunk in document["chunks"]}
    for context in result["contexts"]:
        assert context["citation"] in result["citations"]
        assert context["citation"] in context["source_chunk_citations"]
        assert all(citation in result["citations"] for path in context["paths"] for citation in path["citations"])


def test_graph_rag_preserves_explicit_relation_type_and_avoids_substring_seeds(tmp_path: Path):
    graph = GraphRAGIndex(tmp_path / "graph.json")
    document = ingest_document("tools.md", b"Knowwise uses LangGraph and Neo4j.")
    graph.index_document(document)

    relation_types = {
        relation["relation_type"]
        for relation in graph._read()["relations"].values()
    }
    assert "uses" in relation_types
    assert graph.retrieve("What is the office parking allowance?")["contexts"] == []


def test_delete_removes_document_chunks_entities_relations_and_retrieval(tmp_path: Path):
    graph = GraphRAGIndex(tmp_path / "graph.json")
    document = _document()
    graph.index_document(document)
    assert graph.delete_document(document["document_id"]) is True
    assert graph.delete_document(document["document_id"]) is False
    assert graph.status()["document_count"] == 0
    assert graph.status()["chunk_count"] == 0
    assert graph.retrieve("Python")["contexts"] == []


def test_safe_fallback_for_corrupt_index_and_unconfigured_neo4j(tmp_path: Path):
    path = tmp_path / "graph.json"
    path.write_text("not json", encoding="utf-8")
    graph = GraphRAGIndex(path)
    assert graph.retrieve("anything") == {"query": "anything", "paths": [], "contexts": [], "citations": []}
    assert Neo4jGraphWriter().upsert({}, [], []) is False


def test_neo4j_writer_uses_fixed_parameterized_relation_cypher():
    assert "$source_entity_id" in UPSERT_RELATION_CYPHER
    assert "$target_entity_id" in UPSERT_RELATION_CYPHER
    assert "$relation_type" in UPSERT_RELATION_CYPHER
    assert "RELATED_TO" in UPSERT_RELATION_CYPHER
    assert "{relation_type}" not in UPSERT_RELATION_CYPHER


def test_neo4j_paths_resolve_to_live_passages_in_hybrid_workflow(tmp_path, monkeypatch):
    store = DocumentStore(tmp_path / "documents.json", HybridRetriever(mode="hybrid"))
    document = store.upsert(_document())
    chunk = next(item for item in document["chunks"] if "reports to Bob" in item["text"])
    adapter = Neo4jGraphAdapter(Neo4jConfig("bolt://example", "neo4j", "password"))

    def read(cypher, parameters):
        assert "[:RELATED_TO*1..2]" in cypher
        assert parameters["document_ids"] == [document["document_id"]]
        return [
            {"citation": chunk["citation"], "entities": ["Alice", "Bob"], "relations": []},
            {"citation": "deleted#chunk-0", "entities": [], "relations": []},
        ]

    monkeypatch.setattr(adapter, "read", read)
    monkeypatch.setattr("graph.get_graph_adapter", lambda: adapter)
    result = app_graph.invoke({"query": "Who reports to Bob?", "document_store": store})

    evidence = next(item for item in result["evidence"] if item["citation"] == chunk["citation"])
    assert evidence["citation"] == chunk["citation"]
    assert evidence["text"] == chunk["text"]
    assert {"bm25", "neo4j"} <= set(evidence["retrieval_sources"])
    assert evidence["vector_score"] is not None
    assert result["citations"] == [row["citation"] for row in result["evidence"]]
    assert "deleted#chunk-0" not in result["citations"]


def test_compose_hybrid_retrieval():
    url = os.getenv("KNOWWISE_COMPOSE_API_URL")
    if not url:
        pytest.skip("requires the running Compose stack")
    with httpx.Client(base_url=url, timeout=15) as client:
        upload = client.post(
            "/documents", files={"file": ("candidate.md", b"Alice reports to Bob.")}
        )
        upload.raise_for_status()
        document_id = upload.json()["document_id"]
        query = {"query": "Which candidate reports to Bob?"}
        try:
            response = client.post("/query", json=query)
            response.raise_for_status()
            result = response.json()
            assert result["agent"]["name"] == "hr_agent"
            assert result["graph_context"]["status"]["neo4j_result_count"] > 0
            evidence = next(item for item in result["evidence"] if item["document_id"] == document_id)
            assert {"bm25", "faiss", "neo4j"} <= set(evidence["retrieval_sources"])
            assert evidence["citation"] in result["citations"]
        finally:
            client.delete(f"/documents/{document_id}").raise_for_status()
        response = client.post("/query", json=query)
        response.raise_for_status()
        assert all(item["document_id"] != document_id for item in response.json()["evidence"])
