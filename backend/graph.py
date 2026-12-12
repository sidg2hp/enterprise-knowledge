"""Route enterprise questions through domain specialists and grounded retrieval."""

from __future__ import annotations

import re
from pathlib import PurePath
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

try:  # Support both `uvicorn main:app` from backend/ and package imports.
    from .graph_adapter import get_graph_adapter
    from .knowledge import get_document_store
    from .evaluation import validate_citations
    from .llm import AnswerReview, review_grounded_answer, try_generate_grounded_answer
except ImportError:  # pragma: no cover - exercised by the direct server command
    from graph_adapter import get_graph_adapter
    from knowledge import get_document_store
    from evaluation import validate_citations
    from llm import AnswerReview, review_grounded_answer, try_generate_grounded_answer


DOMAINS = ("HR", "POLICY", "PRECEDENT", "FINANCE", "ENGINEERING", "GENERAL")

_DOMAIN_KEYWORDS: dict[str, tuple[str, ...]] = {
    "HR": (
        "resume",
        "candidate",
        "hire",
        "hr",
        "recruit",
        "employee",
        "interview",
        "onboarding",
        "benefits",
        "performance",
    ),
    "POLICY": (
        "policy",
        "policies",
        "audit",
        "compliance",
        "regulation",
        "rule",
        "procedure",
        "guideline",
        "governance",
    ),
    "PRECEDENT": (
        "precedent",
        "history",
        "historical",
        "previous",
        "prior",
        "case",
        "decision",
        "ruling",
    ),
    "FINANCE": (
        "finance",
        "financial",
        "budget",
        "cost",
        "revenue",
        "expense",
        "invoice",
        "pricing",
        "forecast",
        "payroll",
        "profit",
    ),
    "ENGINEERING": (
        "engineering",
        "engineer",
        "code",
        "software",
        "api",
        "architecture",
        "deploy",
        "deployment",
        "bug",
        "database",
        "langgraph",
        "infrastructure",
    ),
}

_DOMAIN_PROFILES: dict[str, dict[str, str]] = {
    "HR": {
        "specialist": "hr_agent",
        "focus": "people, recruiting, employee, and talent records",
        "answer_focus": "Identify the applicable role, employee group, or hiring stage when supported.",
    },
    "POLICY": {
        "specialist": "policy_agent",
        "focus": "rules, controls, procedures, and compliance guidance",
        "answer_focus": "State the applicable rule, its scope, and any exceptions explicitly documented.",
    },
    "PRECEDENT": {
        "specialist": "precedent_agent",
        "focus": "prior decisions, historical cases, and institutional precedent",
        "answer_focus": "Identify the closest prior decision and any documented differences from this case.",
    },
    "FINANCE": {
        "specialist": "finance_agent",
        "focus": "budgets, costs, financial operations, and forecasts",
        "answer_focus": "Preserve documented amounts, units, periods, and approval requirements.",
    },
    "ENGINEERING": {
        "specialist": "engineering_agent",
        "focus": "software, systems, architecture, and technical operations",
        "answer_focus": "Preserve documented prerequisites, operational steps, and affected systems.",
    },
    "GENERAL": {
        "specialist": "general_agent",
        "focus": "cross-functional enterprise knowledge",
        "answer_focus": "Answer the question directly and retain any documented conditions.",
    },
}


class GraphState(TypedDict, total=False):
    query: str
    document_store: Any
    domain: str
    domain_metadata: dict[str, Any]
    agent_metadata: dict[str, Any]
    preferred_document_terms: tuple[str, ...]
    answer_focus: str
    evidence: list[dict[str, Any]]
    graph_context: list[dict[str, Any]]
    graph_context_status: dict[str, Any]
    response: str
    citations: list[str]
    abstained: bool
    generation_mode: str
    draft_review: AnswerReview


_ABSTENTION = "I don't have enough evidence in the knowledge base to answer that."
_CITATION_MARKER = re.compile(r"\[([^\[\]\r\n]+)\]")


def _keyword_matches(query: str, keywords: tuple[str, ...]) -> list[str]:
    # Word boundaries avoid classifying "costume" as FINANCE because it starts
    # with "cost", while keeping the matching rules deterministic and inspectable.
    lowered = query.lower()
    return [word for word in keywords if re.search(rf"\b{re.escape(word)}\b", lowered)]


def query_analyzer(state: GraphState) -> dict[str, Any]:
    """Classify a query and expose enough metadata to audit routing."""

    query = state.get("query", "").strip()
    matches = {domain: _keyword_matches(query, keywords) for domain, keywords in _DOMAIN_KEYWORDS.items()}
    ranked = sorted(matches, key=lambda domain: (-len(matches[domain]), DOMAINS.index(domain)))
    best = ranked[0] if ranked and matches[ranked[0]] else "GENERAL"
    matched = matches.get(best, [])
    score = len(matched)
    confidence = round(min(1.0, score / 3), 3) if best != "GENERAL" else 0.0
    profile = _DOMAIN_PROFILES[best]
    metadata = {
        "domain": best,
        "confidence": confidence,
        "matched_keywords": matched,
        "routing_reason": (
            f"matched {', '.join(matched)}"
            if matched
            else "no specialist keywords matched; using cross-functional routing"
        ),
        "specialist": profile["specialist"],
    }
    return {"domain": best, "domain_metadata": metadata}


def _specialist_node(state: GraphState, domain: str) -> dict[str, Any]:
    profile = _DOMAIN_PROFILES[domain]
    metadata = dict(state.get("domain_metadata", {}))
    metadata.update(
        {
            "domain": domain,
            "specialist": profile["specialist"],
            "focus": profile["focus"],
            "evidence_policy": "Use retrieved passages only; abstain when they do not support an answer.",
        }
    )
    return {
        "domain": domain,
        "domain_metadata": metadata,
        "agent_metadata": {
            "name": profile["specialist"],
            "domain": domain,
            "focus": profile["focus"],
            "mode": "deterministic_extract_then_synthesize",
        },
        "preferred_document_terms": _DOMAIN_KEYWORDS.get(domain, ()),
        "answer_focus": profile["answer_focus"],
    }


def hr_agent(state: GraphState) -> dict[str, Any]:
    return _specialist_node(state, "HR")


def policy_agent(state: GraphState) -> dict[str, Any]:
    return _specialist_node(state, "POLICY")


def precedent_agent(state: GraphState) -> dict[str, Any]:
    return _specialist_node(state, "PRECEDENT")


def finance_agent(state: GraphState) -> dict[str, Any]:
    return _specialist_node(state, "FINANCE")


def engineering_agent(state: GraphState) -> dict[str, Any]:
    return _specialist_node(state, "ENGINEERING")


def general_agent(state: GraphState) -> dict[str, Any]:
    return _specialist_node(state, "GENERAL")


def _route_domain(state: GraphState) -> str:
    domain = state.get("domain", "GENERAL")
    return domain if domain in DOMAINS else "GENERAL"


def graph_context_retriever(state: GraphState) -> dict[str, Any]:
    """Retrieve local graph context and optionally augment it with Neo4j rows."""

    store = state.get("document_store") or get_document_store()
    local_context: list[dict[str, Any]] = []
    try:
        local_context = store.graph_search(state.get("query", ""))
    except (ValueError, RuntimeError, OSError):
        # The graph is an enhancement; lexical retrieval must keep working.
        local_context = []
    local_status = store.graph_status()

    adapter = get_graph_adapter()
    status = adapter.status()
    context = list(local_context)
    neo4j_context: list[dict[str, Any]] = []
    try:
        if adapter.configured:
            neo4j_context = adapter.search_context(
                state.get("query", ""),
                document_ids=[document["document_id"] for document in store.list_documents()],
            )
            context.extend({**item, "source": "neo4j"} for item in neo4j_context)
        status = adapter.status()
    except (AttributeError, ValueError, RuntimeError, OSError):
        # The graph is an enhancement; lexical retrieval must keep working.
        status = {**status, "enabled": False, "reason": "query_unavailable"}
    finally:
        adapter.close()
    # Keep the existing ``enabled`` field tied to the optional Neo4j adapter so
    # current API clients retain their meaning, and expose local GraphRAG state
    # alongside it.
    status = {
        **status,
        "local_enabled": bool(local_status.get("enabled", True)),
        "local_result_count": len(local_context),
        "neo4j_result_count": len(neo4j_context),
    }
    return {"graph_context": context, "graph_context_status": status}


def real_retriever(state: GraphState) -> dict[str, Any]:
    """Fuse lexical evidence with citation-linked GraphRAG context."""

    store = state.get("document_store") or get_document_store()
    passages = {item["citation"]: item for item in store.passages()}
    ranked = store.retriever.retrieve(state.get("query", ""), list(passages.values()), limit=15)
    graph_context = state.get("graph_context", [])
    by_citation = {}
    for rank, item in enumerate(ranked, start=1):
        sources = []
        if item["lexical_score"] > 0 and item["retriever_mode"] != "vector":
            sources.append("bm25")
        if item["vector_score"] is not None:
            sources.append(item["retrieval"]["vector_backend"])
        by_citation[item["citation"]] = {
            **item,
            "score": 1 / (10 + rank),
            "retrieval_sources": sources,
        }
    ranks: dict[str, int] = {}
    for item in graph_context:
        source = item.get("source", "graph_rag")
        ranks[source] = ranks.get(source, 0) + 1
        citation = item.get("citation")
        if citation not in passages:
            continue
        existing = by_citation.setdefault(citation, {
            **passages[citation],
            "score": 0.0,
            "lexical_score": 0.0,
            "vector_score": None,
            "retriever_mode": "graph_rag",
            "retrieval_sources": [],
            "graph_paths": [],
            "matched_terms": item.get("matched_entities", []),
            "retrieval": {
                "mode": "graph_rag",
                "lexical_score": 0.0,
                "vector_score": None,
                "vector_backend": "disabled",
            },
        })
        prior = existing.get("graph_score", 0.0)
        graph_score = max(prior, 1 / (10 + ranks[source]))
        existing["score"] += graph_score - prior
        existing["graph_score"] = graph_score
        existing["retrieval"]["graph_score"] = graph_score
        if source not in existing["retrieval_sources"]:
            existing["retrieval_sources"].append(source)
        paths = existing.setdefault("graph_paths", [])
        paths.extend(path for path in item.get("graph_paths", []) if path not in paths)
    evidence = list(by_citation.values())
    for item in evidence:
        filename = PurePath(item["filename"]).stem.replace("_", " ")
        if _keyword_matches(filename, state.get("preferred_document_terms", ())):
            item["score"] += 0.01
            item["retrieval"]["domain_preferred"] = True
    evidence.sort(key=lambda item: (-float(item.get("score", 0.0)), str(item.get("citation", ""))))
    return {"evidence": evidence[:5]}


def synthesizer(state: GraphState) -> dict[str, Any]:
    """Draft an answer for the evaluation node to verify."""
    evidence = state.get("evidence", [])
    if not evidence:
        return _abstain("abstention")
    generated, generation_mode = try_generate_grounded_answer(
        state.get("query", ""),
        state.get("domain", "GENERAL"),
        evidence,
        [
            {"citation": item["citation"], "paths": item["graph_paths"]}
            for item in evidence if item.get("graph_paths")
        ],
        answer_focus=state.get("answer_focus", ""),
    )
    if generated == "INSUFFICIENT_EVIDENCE":
        return _abstain("ollama-abstention")
    if generated:
        return {"response": generated, "generation_mode": generation_mode}
    return _extractive_answer(evidence, generation_mode)


def _abstain(mode: str) -> dict[str, Any]:
    return {"response": _ABSTENTION, "citations": [], "abstained": True, "generation_mode": mode}


def _extractive_answer(evidence: list[dict[str, Any]], mode: str) -> dict[str, Any]:
    excerpts = [f"{item['text']} [{item['citation']}]" for item in evidence]
    return {
        "response": "Based on the knowledge base: " + " ".join(excerpts),
        "citations": [item["citation"] for item in evidence],
        "abstained": False,
        "generation_mode": mode,
    }


def evaluator(state: GraphState) -> dict[str, Any]:
    """Validate inline citation IDs and gate model answers on semantic review."""
    if state.get("generation_mode") != "ollama":
        return {"draft_review": {"status": "not_run"}}
    evidence = state.get("evidence", [])
    answer = state.get("response", "")
    citations = list(dict.fromkeys(_CITATION_MARKER.findall(answer)))
    if not citations or not validate_citations(citations, evidence).valid:
        review: AnswerReview = {"status": "invalid_inline_citations", "citations_accurate": False}
    else:
        cited = [item for item in evidence if item["citation"] in citations]
        review = review_grounded_answer(state.get("query", ""), answer, cited)
        if review["status"] == "passed":
            return {"citations": citations, "abstained": False, "draft_review": review}
    return {**_extractive_answer(evidence, "extractive-fallback"), "draft_review": review}


workflow = StateGraph(GraphState)
workflow.add_node("query_analyzer", query_analyzer)
workflow.add_node("hr_agent", hr_agent)
workflow.add_node("policy_agent", policy_agent)
workflow.add_node("precedent_agent", precedent_agent)
workflow.add_node("finance_agent", finance_agent)
workflow.add_node("engineering_agent", engineering_agent)
workflow.add_node("general_agent", general_agent)
workflow.add_node("graph_context", graph_context_retriever)
workflow.add_node("retriever", real_retriever)
workflow.add_node("synthesizer", synthesizer)
workflow.add_node("evaluator", evaluator)
workflow.set_entry_point("query_analyzer")
workflow.add_conditional_edges(
    "query_analyzer",
    _route_domain,
    {domain: f"{domain.lower()}_agent" for domain in DOMAINS},
)
for _domain in DOMAINS:
    workflow.add_edge(f"{_domain.lower()}_agent", "graph_context")
workflow.add_edge("graph_context", "retriever")
workflow.add_edge("retriever", "synthesizer")
workflow.add_edge("synthesizer", "evaluator")
workflow.add_edge("evaluator", END)
app_graph = workflow.compile()


__all__ = [
    "DOMAINS",
    "GraphState",
    "app_graph",
    "engineering_agent",
    "evaluator",
    "finance_agent",
    "general_agent",
    "graph_context_retriever",
    "hr_agent",
    "policy_agent",
    "precedent_agent",
    "query_analyzer",
    "real_retriever",
    "synthesizer",
]
