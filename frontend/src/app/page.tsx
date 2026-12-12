"use client";

import {
  ChangeEvent,
  FormEvent,
  useEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import Link from "next/link";
import { SourceAtlas } from "./source-atlas";
import {
  parseStoredCorpus,
  readCorpusSnapshot,
  serverCorpusSnapshot,
  subscribeCorpus,
  writeCorpusSnapshot,
  type CorpusSource,
} from "../lib/corpus-store";

type IconName =
  | "activity"
  | "arrow-up"
  | "book"
  | "check"
  | "chevron-down"
  | "chevron-right"
  | "clock"
  | "cloud-upload"
  | "file"
  | "file-text"
  | "folder"
  | "grid"
  | "info"
  | "message"
  | "more"
  | "plus"
  | "search"
  | "shield"
  | "sparkles"
  | "trash"
  | "x";

type DocumentStatus = "Ready" | "Processing" | "Needs review";

type KnowledgeDocument = {
  id: string;
  name: string;
  type: string;
  size: string;
  updated: string;
  status: DocumentStatus;
};

type Source = {
  id: string;
  title: string;
  detail: string;
  score: number;
  snippet: string;
  citation: string;
};

type AssistantMessage = {
  question: string;
  answer: string;
  domain?: string;
  citations: string[];
  sources: Source[];
  abstained: boolean;
  generationMode: string;
  retrievalMode: string;
  groundedness?: number;
  citationValidity?: number;
};

const API_URL = (process.env.NEXT_PUBLIC_API_URL || "/api").replace(/\/$/, "");

const DEMO_MODE = API_URL === "/api";

type ApiDocument = {
  document_id: string;
  filename: string;
  extension: string;
  size_bytes: number;
  chunk_count: number;
};

function formatFileSize(bytes: number) {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function mapDocument(document: ApiDocument): KnowledgeDocument {
  return {
    id: document.document_id,
    name: document.filename,
    type: document.extension.replace(".", "").toUpperCase(),
    size: formatFileSize(document.size_bytes),
    updated: `${document.chunk_count} chunk${document.chunk_count === 1 ? "" : "s"}`,
    status: "Ready",
  };
}

const suggestedQuestions = [
  "What is our remote work policy?",
  "Summarize our hiring process",
  "What made Project X successful?",
];

function Icon({ name, size = 18 }: { name: IconName; size?: number }) {
  const common = {
    width: size,
    height: size,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.8,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
    "aria-hidden": true,
  };

  const paths: Record<IconName, React.ReactNode> = {
    activity: (
      <>
        <path d="M3 12h4l2.3-7 4.4 14 2.3-7H21" />
      </>
    ),
    "arrow-up": (
      <>
        <path d="m5 12 7-7 7 7" />
        <path d="M12 19V5" />
      </>
    ),
    book: (
      <>
        <path d="M4 5.5A2.5 2.5 0 0 1 6.5 3H20v16H6.5A2.5 2.5 0 0 0 4 21.5z" />
        <path d="M4 5.5v16" />
        <path d="M8 7h8M8 11h7" />
      </>
    ),
    check: <path d="m5 12 4 4L19 6" />,
    "chevron-down": <path d="m6 9 6 6 6-6" />,
    "chevron-right": <path d="m9 18 6-6-6-6" />,
    clock: (
      <>
        <circle cx="12" cy="12" r="8.5" />
        <path d="M12 7v5l3 2" />
      </>
    ),
    "cloud-upload": (
      <>
        <path d="M16 16l-4-4-4 4" />
        <path d="M12 12v9" />
        <path d="M20.4 17.5A4.5 4.5 0 0 0 19 9h-1.2A6 6 0 0 0 6 10.5 3.5 3.5 0 0 0 6.5 17" />
      </>
    ),
    file: (
      <>
        <path d="M14 2.5H6.5A1.5 1.5 0 0 0 5 4v16a1.5 1.5 0 0 0 1.5 1.5h11A1.5 1.5 0 0 0 19 20V7.5z" />
        <path d="M14 2.5V8h5" />
      </>
    ),
    "file-text": (
      <>
        <path d="M14 2.5H6.5A1.5 1.5 0 0 0 5 4v16a1.5 1.5 0 0 0 1.5 1.5h11A1.5 1.5 0 0 0 19 20V7.5z" />
        <path d="M14 2.5V8h5M8 12h8M8 16h6" />
      </>
    ),
    folder: (
      <>
        <path d="M3.5 6.5A1.5 1.5 0 0 1 5 5h5l2 2h7.5A1.5 1.5 0 0 1 21 8.5v9A1.5 1.5 0 0 1 19.5 19h-14A1.5 1.5 0 0 1 4 17.5z" />
      </>
    ),
    grid: (
      <>
        <rect x="4" y="4" width="6" height="6" rx="1" />
        <rect x="14" y="4" width="6" height="6" rx="1" />
        <rect x="4" y="14" width="6" height="6" rx="1" />
        <rect x="14" y="14" width="6" height="6" rx="1" />
      </>
    ),
    info: (
      <>
        <circle cx="12" cy="12" r="8.5" />
        <path d="M12 11v5M12 8h.01" />
      </>
    ),
    message: (
      <>
        <path d="M20 11.5a7.5 7.5 0 0 1-8 7.5 8.3 8.3 0 0 1-3.7-.9L4 20l1.8-3.7A7.2 7.2 0 0 1 4 11.5 7.5 7.5 0 0 1 12 4a7.5 7.5 0 0 1 8 7.5Z" />
      </>
    ),
    more: (
      <>
        <circle cx="5" cy="12" r="1" fill="currentColor" stroke="none" />
        <circle cx="12" cy="12" r="1" fill="currentColor" stroke="none" />
        <circle cx="19" cy="12" r="1" fill="currentColor" stroke="none" />
      </>
    ),
    plus: (
      <>
        <path d="M12 5v14M5 12h14" />
      </>
    ),
    search: (
      <>
        <circle cx="10.8" cy="10.8" r="6.5" />
        <path d="m16 16 4.5 4.5" />
      </>
    ),
    shield: (
      <>
        <path d="M12 3 19 6v5.7c0 4.3-2.8 7.5-7 9.3-4.2-1.8-7-5-7-9.3V6z" />
        <path d="m9 12 2 2 4-4" />
      </>
    ),
    sparkles: (
      <>
        <path d="m12 3-1.2 4.1L7 8.5l3.8 1.4L12 14l1.2-4.1L17 8.5l-3.8-1.4z" />
        <path d="m19 14-.6 2.4L16 17l2.4.6L19 20l.6-2.4L22 17l-2.4-.6z" />
      </>
    ),
    trash: (
      <>
        <path d="M4 7h16M10 11v5M14 11v5" />
        <path d="m6 7 .7 13h10.6L18 7M9 7l.7-3h4.6l.7 3" />
      </>
    ),
    x: (
      <>
        <path d="m6 6 12 12M18 6 6 18" />
      </>
    ),
  };

  return <svg {...common}>{paths[name]}</svg>;
}

export default function Home() {
  const [boardView, setBoardView] = useState(true);
  const snapshot = useSyncExternalStore(
    subscribeCorpus,
    readCorpusSnapshot,
    serverCorpusSnapshot,
  );
  const savedSources = useMemo(() => parseStoredCorpus(snapshot), [snapshot]);
  const [fetchedSources, setFetchedSources] = useState<CorpusSource[]>([]);
  const [apiDocuments, setApiDocuments] = useState<KnowledgeDocument[]>([]);
  const [pendingDocuments, setPendingDocuments] = useState<KnowledgeDocument[]>(
    [],
  );
  const sources = DEMO_MODE ? (savedSources ?? fetchedSources) : fetchedSources;
  const documents = [
    ...pendingDocuments,
    ...(DEMO_MODE ? sources.map(mapDocument) : apiDocuments),
  ];
  const [query, setQuery] = useState("");
  const [activeQuery, setActiveQuery] = useState("");
  const [message, setMessage] = useState<AssistantMessage | null>(null);
  const [isQuerying, setIsQuerying] = useState(false);
  const [queryError, setQueryError] = useState("");
  const [uploadError, setUploadError] = useState("");
  const [documentError, setDocumentError] = useState("");
  const [uploading, setUploading] = useState(false);
  const [filter, setFilter] = useState("");
  const fileInputRef = useRef<HTMLInputElement>(null);

  const [reader, setReader] = useState<CorpusSource | null>(null);
  const [showAbout, setShowAbout] = useState(false);
  const [copied, setCopied] = useState(false);
  const readerRef = useRef<HTMLElement>(null);
  const readerOpener = useRef<HTMLElement | null>(null);
  const composerRef = useRef<HTMLTextAreaElement>(null);
  useEffect(() => {
    if (reader) readerRef.current?.focus();
    else readerOpener.current?.focus();
  }, [reader]);
  useEffect(() => {
    const focus = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        composerRef.current?.focus();
      }
    };
    window.addEventListener("keydown", focus);
    return () => window.removeEventListener("keydown", focus);
  }, []);

  const readyCount = documents.filter(
    (document) => document.status === "Ready",
  ).length;
  const filteredDocuments = documents.filter((document) =>
    document.name.toLowerCase().includes(filter.toLowerCase()),
  );

  function applySources(items: CorpusSource[]) {
    writeCorpusSnapshot(items);
    setDocumentError("");
  }
  async function refreshDocuments() {
    const response = await fetch(`${API_URL}/documents`);
    if (!response.ok) throw new Error("Knowledge service unavailable");
    const data = (await response.json()) as {
      documents?: ApiDocument[];
      sources?: CorpusSource[];
    };
    if (DEMO_MODE) applySources(data.sources ?? []);
    else setApiDocuments((data.documents ?? []).map(mapDocument));
  }
  useEffect(() => {
    let cancelled = false;
    if (DEMO_MODE && parseStoredCorpus(readCorpusSnapshot()) !== null) return;
    fetch(`${API_URL}/documents`)
      .then(async (response) => {
        if (!response.ok) throw new Error("Knowledge service unavailable");
        const data = (await response.json()) as {
          documents?: ApiDocument[];
          sources?: CorpusSource[];
        };
        if (cancelled) return;
        if (DEMO_MODE) {
          const items = data.sources ?? [];
          setFetchedSources(items);
        } else setApiDocuments((data.documents ?? []).map(mapDocument));
      })
      .catch(() => {
        if (!cancelled)
          setDocumentError(
            "The knowledge service is unavailable. Please try again shortly.",
          );
      });
    return () => {
      cancelled = true;
    };
  }, []);

  async function handleQuery(
    event?: FormEvent<HTMLFormElement>,
    suggestedQuery?: string,
  ) {
    event?.preventDefault();
    const nextQuery = (suggestedQuery ?? query).trim();
    if (!nextQuery || isQuerying) return;
    if (DEMO_MODE && !sources.length) {
      setQueryError(
        "Add a source or restore the sample corpus before searching.",
      );
      return;
    }

    setQuery(nextQuery);
    setActiveQuery(nextQuery);
    setIsQuerying(true);
    setQueryError("");
    setMessage(null);

    try {
      const response = await fetch(`${API_URL}/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: nextQuery,
          ...(DEMO_MODE
            ? {
                documents: sources.map((source) => ({
                  filename: source.filename,
                  text: source.text,
                })),
              }
            : {}),
        }),
      });
      if (!response.ok)
        throw new Error(`Request failed with status ${response.status}`);
      const data = (await response.json()) as {
        response?: string;
        domain?: string;
        citations?: string[];
        evidence?: Array<{
          citation: string;
          filename: string;
          text: string;
          score: number;
          chunk_index: number;
        }>;
        abstained?: boolean;
        generation_mode?: string;
        retrieval?: { mode?: string };
        evaluation?: { groundedness?: number; citation_validity?: number };
      };
      const citations = Array.isArray(data.citations) ? data.citations : [];
      setMessage({
        question: nextQuery,
        answer:
          data.response || "I found no answer in the connected knowledge base.",
        domain: data.domain,
        citations,
        abstained: data.abstained ?? citations.length === 0,
        generationMode: data.generation_mode ?? "unknown",
        retrievalMode: data.retrieval?.mode ?? "none",
        groundedness: data.evaluation?.groundedness,
        citationValidity: data.evaluation?.citation_validity,
        sources: (data.evidence ?? []).map((item) => ({
          id: item.citation,
          title: item.filename,
          detail: `Chunk ${item.chunk_index + 1}`,
          score: item.score,
          snippet: item.text,
          citation: item.citation,
        })),
      });
    } catch {
      setQueryError(
        "The knowledge service could not complete this search. Please try again shortly.",
      );
    } finally {
      setIsQuerying(false);
    }
  }

  async function handleFiles(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;

    setUploading(true);
    setUploadError("");
    const temporaryId = `${file.name}-${file.lastModified}`;
    setPendingDocuments((current) => [
      {
        id: temporaryId,
        name: file.name,
        type: file.name.split(".").pop()?.toUpperCase() || "FILE",
        size: formatFileSize(file.size),
        updated: "Uploading now",
        status: "Processing",
      },
      ...current,
    ]);

    try {
      if (DEMO_MODE) {
        if (!/\.(txt|md|markdown)$/i.test(file.name))
          throw new Error("Use a TXT or Markdown file.");
        if (file.size > 64 * 1024)
          throw new Error("Each source must be at most 64 KiB.");
        if (sources.length >= 10)
          throw new Error("Remove a source before adding more than 10.");
        if (
          sources.reduce((sum, source) => sum + source.size_bytes, 0) +
            file.size >
          200 * 1024
        )
          throw new Error("Combined corpus must be at most 200 KiB.");
        const text = new TextDecoder("utf-8", { fatal: true }).decode(
          await file.arrayBuffer(),
        );
        const response = await fetch(`${API_URL}/documents`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ filename: file.name, text }),
        });
        if (!response.ok) throw new Error("The document could not be indexed.");
        const source = (await response.json()) as CorpusSource;
        applySources([
          ...sources.filter((item) => item.document_id !== source.document_id),
          source,
        ]);
      } else {
        const formData = new FormData();
        formData.append("file", file);
        const response = await fetch(`${API_URL}/documents`, {
          method: "POST",
          body: formData,
        });
        if (!response.ok) throw new Error("Upload failed");
        await refreshDocuments();
      }
    } catch (error) {
      setUploadError(
        error instanceof Error
          ? error.message
          : "Could not index this document.",
      );
    } finally {
      setPendingDocuments((current) =>
        current.filter((document) => document.id !== temporaryId),
      );
      setUploading(false);
    }
  }

  function openSource(filename: string, citation?: string) {
    const documentId = citation?.split("#")[0];
    const source = sources.find((item) =>
      documentId ? item.document_id === documentId : item.filename === filename,
    );
    if (source) {
      readerOpener.current = document.activeElement as HTMLElement;
      setReader(source);
    }
  }
  function closeReader() {
    setReader(null);
  }
  function answerParts() {
    if (!message) return null;
    const clean = message.answer
      .replace(/^Based on the knowledge base:\s*/, "")
      .replace(/GraphRAG connected:[\s\S]*?(?=#)/, "")
      .replace(/# Illustrative demo company: /g, "\n\n")
      .replace(/# /g, "\n\n");
    return clean
      .trim()
      .split(/(\[doc_[^\]]+\])/g)
      .map((part, index) => {
        const citation = part.startsWith("[doc_") ? part.slice(1, -1) : "";
        const sourceIndex = message.sources.findIndex(
          (source) => source.citation === citation,
        );
        return sourceIndex >= 0 ? (
          <button
            className="citation-ref"
            key={index}
            onClick={() =>
              openSource(
                message.sources[sourceIndex].title,
                message.sources[sourceIndex].citation,
              )
            }
            aria-label={`Open citation ${sourceIndex + 1}: ${message.sources[sourceIndex].title}`}
          >
            {sourceIndex + 1}
          </button>
        ) : (
          <span key={index}>{part}</span>
        );
      });
  }
  return (
    <div className={`kw-app ${reader ? "has-reader" : ""}`}>
      <aside className="kw-sidebar">
        <Link className="kw-brand" href="/">
          <svg viewBox="0 0 36 36" aria-hidden="true">
            <path
              d="M18 3 31 11v14L18 33 5 25V11L18 3Z"
              fill="none"
              stroke="currentColor"
            />
            <path
              d="m5 11 13 7 13-7M18 18v15M18 3v15M5 25l13-7 13 7"
              fill="none"
              stroke="currentColor"
            />
          </svg>
          <span>knowwise</span>
        </Link>
        <div className="kw-workspace-label">
          <span className="kw-avatar">S</span>
          <div>
            <strong>KNOWWISE</strong>
            <span>Research workspace</span>
          </div>
        </div>
        <div className="kw-nav-label">WORKSPACE</div>
        <nav aria-label="Workspace navigation">
          <button
            className="active"
            onClick={() => composerRef.current?.focus()}
          >
            <Icon name="message" />
            Ask the library<kbd>⌘ K</kbd>
          </button>
          <Link href="/finance">
            <Icon name="activity" />
            Transaction review
          </Link>
          <a href="#documents">
            <Icon name="book" />
            Source documents<span>{documents.length}</span>
          </a>
          <button
            onClick={() => setShowAbout(!showAbout)}
            aria-expanded={showAbout}
          >
            <Icon name="info" />
            The process
          </button>
        </nav>
        <div className="kw-sidebar-note">
          <span className="kw-note-rule" />
          <p>
            Good answers don’t
            <br />
            ask for your trust.
            <br />
            <em>They show their sources.</em>
          </p>
        </div>
        <div className="kw-sidebar-bottom">
          <div className="kw-storage">
            <span>YOUR LIBRARY</span>
            <strong>
              {formatFileSize(
                sources.reduce((sum, item) => sum + item.size_bytes, 0),
              )}
              <small> / 200 KiB</small>
            </strong>
            <div className="kw-storage-bar">
              <i
                style={{
                  width: `${Math.min(100, (sources.reduce((sum, item) => sum + item.size_bytes, 0) / (200 * 1024)) * 100)}%`,
                }}
              />
            </div>
            <p>
              Saved in this browser.
              <br />
              Isolated for every request.
            </p>
          </div>
          <a
            href="https://github.com/sidg2hp/enterprise-knowledge"
            target="_blank"
            rel="noreferrer"
          >
            View source code
          </a>
          <a href="https://sidg.dev">By Siddhartha Goswami</a>
        </div>
      </aside>
      <main className="kw-main">
        <header className="kw-topbar">
          <span>
            WORKSPACE <span>/</span> ASK THE LIBRARY
          </span>
          <div>
            <span className="kw-ready-mark" /> {readyCount} sources ready
          </div>
        </header>
        <div className="kw-page">
          <section className="kw-intro">
            <div>
              <span className="kw-eyebrow">A RESEARCH ATLAS</span>
              <h1>See what connects.</h1>
            </div>
            <p>
              Move between ideas, follow a thread, and find the source behind
              it.
            </p>
          </section>
          <SourceAtlas
            sources={sources}
            citedIds={
              message?.sources.map((source) => source.citation.split("#")[0]) ??
              []
            }
            onOpen={openSource}
          />
          {showAbout && (
            <section className="kw-about">
              <div>
                <span className="kw-eyebrow">HOW THE DESK WORKS</span>
                <h2>From a question to a source.</h2>
                <p>
                  Documents are chunked and indexed. BM25 finds relevant
                  language; local GraphRAG contributes connected context. An
                  extractive answer brings the evidence together, with citations
                  you can open.
                </p>
              </div>
              <div>
                <h3>A bounded, private-by-design demo.</h3>
                <p>
                  Sample sources are fictional. Your uploads stay in this
                  browser and are sent with each question to a request-scoped
                  store, discarded after the response. No shared public library,
                  paid model API or account is required.
                </p>
                <p>
                  TXT / Markdown · 10 sources · 64 KiB each · 200 KiB total.
                  Verify important details in the source text.
                </p>
              </div>
            </section>
          )}
          <div className="kw-desk">
            <section className="kw-question-column" id="ask">
              <form
                className={`kw-composer ${isQuerying ? "working" : ""}`}
                onSubmit={handleQuery}
              >
                <label htmlFor="kw-question">
                  WHAT WOULD YOU LIKE TO KNOW?
                </label>
                <textarea
                  id="kw-question"
                  ref={composerRef}
                  value={query}
                  onChange={(event) => setQuery(event.target.value)}
                  onKeyDown={(event) => {
                    if (
                      (event.metaKey || event.ctrlKey) &&
                      event.key === "Enter"
                    ) {
                      event.preventDefault();
                      void handleQuery();
                    }
                  }}
                  placeholder="Ask something your documents can answer…"
                  rows={3}
                />
                <div>
                  <span>
                    <Icon name="book" size={15} />
                    {readyCount} sources in context
                  </span>
                  <button type="submit" disabled={!query.trim() || isQuerying}>
                    {isQuerying ? "Finding evidence…" : "Find answer"}
                    <Icon name="search" size={16} />
                  </button>
                </div>
              </form>
              {!message && !isQuerying && !queryError && (
                <>
                  <div className="kw-prompts">
                    <span>START WITH THE SAMPLE LIBRARY</span>
                    {suggestedQuestions.map((suggestion, index) => (
                      <button
                        key={suggestion}
                        onClick={() => void handleQuery(undefined, suggestion)}
                      >
                        <Icon
                          name={
                            index === 0
                              ? "shield"
                              : index === 1
                                ? "folder"
                                : "activity"
                          }
                          size={17}
                        />
                        {suggestion}
                      </button>
                    ))}
                  </div>
                  <div className="kw-empty">
                    <div className="kw-empty-heading">
                      <span className="kw-eyebrow">
                        A LITTLE CONTEXT GOES A LONG WAY
                      </span>
                      <button
                        className="board-view-toggle"
                        aria-pressed={boardView}
                        onClick={() => setBoardView(!boardView)}
                      >
                        {boardView ? "VIEW: EXCERPTS" : "VIEW: FILES"}
                      </button>
                    </div>
                    <h2>Start with what you know.</h2>
                    <p>
                      We’ve left a few fictional notes on your desk. Open one,
                      or bring a document of your own.
                    </p>
                    <div
                      className={`kw-paper-stack ${boardView ? "is-board" : "is-index"}`}
                    >
                      {sources.slice(0, 3).map((source, index) => (
                        <button
                          key={source.document_id}
                          className={`kw-paper paper-${index}`}
                          onClick={() =>
                            openSource(source.filename, source.document_id)
                          }
                        >
                          <div>
                            <Icon name="file-text" size={17} />
                            <span>
                              {source.extension.toUpperCase().replace(".", "")}
                            </span>
                          </div>
                          <strong>
                            {source.filename
                              .replace(/\.(md|txt|markdown)$/i, "")
                              .replaceAll("-", " ")}
                          </strong>
                          <p>
                            {source.text
                              .replace(/^#.*\n/, "")
                              .trim()
                              .slice(0, 120)}
                            …
                          </p>
                          <span className="kw-paper-footer">Open source</span>
                        </button>
                      ))}
                    </div>
                  </div>
                </>
              )}
              {isQuerying && (
                <div className="kw-loading" role="status">
                  <div className="kw-scan-line" />
                  <span className="kw-eyebrow">READING THE LIBRARY</span>
                  <h2>Following the evidence.</h2>
                  <p>
                    Retrieving relevant passages and connecting their sources.
                  </p>
                  <div className="kw-skeleton-line" />
                  <div className="kw-skeleton-line short" />
                </div>
              )}
              {queryError && !isQuerying && (
                <div className="kw-error" role="alert">
                  <Icon name="info" size={20} />
                  <div>
                    <h3>We couldn’t complete that search.</h3>
                    <p>{queryError}</p>
                    <button
                      onClick={() => void handleQuery(undefined, activeQuery)}
                    >
                      Try again
                    </button>
                  </div>
                </div>
              )}
              {message && !isQuerying && (
                <article className="kw-answer" aria-live="polite">
                  <div className="kw-answer-heading">
                    <span className="kw-eyebrow">EVIDENCE BRIEF</span>
                    <span>
                      {message.domain?.toLowerCase()} / {message.generationMode}
                    </span>
                  </div>
                  <h2>{message.question}</h2>
                  <div className="kw-answer-text">{answerParts()}</div>
                  {message.abstained && (
                    <p className="kw-abstention">
                      <Icon name="info" size={16} />
                      There wasn’t enough matching evidence to answer. Try a
                      more specific question or add a relevant source.
                    </p>
                  )}
                  <div className="kw-evidence-heading">
                    <h3>The paper trail</h3>
                    <span>{message.sources.length} cited passages</span>
                  </div>
                  <div className="kw-evidence-list">
                    {message.sources.map((source, index) => (
                      <button
                        key={source.id}
                        onClick={() =>
                          openSource(source.title, source.citation)
                        }
                      >
                        <span className="kw-citation-number">{index + 1}</span>
                        <div>
                          <strong>{source.title}</strong>
                          <p>
                            {source.snippet.replace(/^#.*\n/, "").slice(0, 155)}
                            {source.snippet.length > 155 ? "…" : ""}
                          </p>
                          <span>
                            {source.detail} · retrieval score{" "}
                            {source.score.toFixed(2)}
                          </span>
                        </div>
                        <Icon name="book" size={16} />
                      </button>
                    ))}
                  </div>
                  <div className="kw-answer-footer">
                    <span>
                      Extractive answer · {message.retrievalMode} retrieval
                    </span>
                    <button
                      className="board-print"
                      onClick={() => window.print()}
                    >
                      Print brief
                    </button>
                    <button
                      onClick={() => {
                        void navigator.clipboard
                          .writeText(message.answer)
                          .then(() => {
                            setCopied(true);
                            setTimeout(() => setCopied(false), 1800);
                          })
                          .catch(() => setCopied(false));
                      }}
                    >
                      {copied ? "Copied" : "Copy answer"}
                    </button>
                  </div>
                </article>
              )}
              <p className="kw-workspace-caption">
                Evidence helps you verify an answer. It doesn’t guarantee
                completeness or factual accuracy.
              </p>
            </section>
            <aside className="kw-library" id="documents">
              <div className="kw-library-heading">
                <div>
                  <span className="kw-eyebrow">ON YOUR DESK</span>
                  <h2>
                    Source library<span>{documents.length}</span>
                  </h2>
                </div>
                <button
                  aria-label="Add a source document"
                  title="Add a source document"
                  onClick={() => fileInputRef.current?.click()}
                  disabled={uploading}
                >
                  <Icon name="plus" size={20} />
                </button>
              </div>
              <label className="kw-filter">
                <Icon name="search" size={16} />
                <input
                  value={filter}
                  onChange={(event) => setFilter(event.target.value)}
                  placeholder="Find a document…"
                  aria-label="Filter documents"
                />
              </label>
              <div className="kw-document-list">
                {filteredDocuments.map((document) => (
                  <div className="kw-document" key={document.id}>
                    <button
                      onClick={() => openSource(document.name, document.id)}
                      aria-label={`Open ${document.name}`}
                    >
                      <span
                        className={`kw-document-icon ${document.type.toLowerCase()}`}
                      >
                        <Icon name="file-text" size={20} />
                      </span>
                      <span>
                        <strong>{document.name}</strong>
                        <small>
                          {document.type} · {document.size} · {document.updated}
                        </small>
                        <span className="kw-doc-status">
                          {document.status === "Ready" ? (
                            <Icon name="check" size={12} />
                          ) : (
                            <Icon name="clock" size={12} />
                          )}{" "}
                          {document.status}
                        </span>
                      </span>
                    </button>
                    {DEMO_MODE && (
                      <button
                        className="kw-remove"
                        aria-label={`Remove ${document.name}`}
                        onClick={() => {
                          applySources(
                            sources.filter(
                              (source) => source.document_id !== document.id,
                            ),
                          );
                          setMessage(null);
                        }}
                        disabled={isQuerying || uploading}
                      >
                        <Icon name="x" size={14} />
                      </button>
                    )}
                  </div>
                ))}
              </div>
              {!filteredDocuments.length && (
                <p className="kw-no-documents">
                  {documents.length
                    ? "No matching documents."
                    : "Your desk is empty. Add a source or restore the sample library."}
                </p>
              )}
              <button
                className="kw-upload"
                onClick={() => fileInputRef.current?.click()}
                disabled={uploading}
              >
                <Icon name="cloud-upload" size={23} />
                <strong>
                  {uploading
                    ? "Indexing your document…"
                    : "Bring your own knowledge."}
                </strong>
                <span>Add a TXT or Markdown file</span>
                <small>64 KiB each / 10 sources maximum</small>
              </button>
              <input
                ref={fileInputRef}
                type="file"
                accept=".txt,.md,.markdown"
                onChange={(event) => void handleFiles(event)}
                hidden
              />
              {uploadError && (
                <p className="kw-inline-error" role="alert">
                  {uploadError}
                </p>
              )}
              {documentError && (
                <p className="kw-inline-error" role="alert">
                  {documentError}
                  <button
                    onClick={() =>
                      void refreshDocuments().catch(() =>
                        setDocumentError("The service is still unavailable."),
                      )
                    }
                  >
                    Retry
                  </button>
                </p>
              )}
              <button
                className="kw-restore"
                disabled={isQuerying || uploading}
                onClick={() => {
                  void refreshDocuments()
                    .then(() => setMessage(null))
                    .catch(() =>
                      setDocumentError("Could not restore sample sources."),
                    );
                }}
              >
                Restore sample library
              </button>
              <div className="kw-library-note">
                <Icon name="shield" size={17} />
                <p>
                  Yours to explore.
                  <br />
                  <span>
                    Your documents aren’t added to anyone else’s workspace.
                  </span>
                </p>
              </div>
            </aside>
          </div>
          <footer className="kw-footer">
            <span>Knowwise / a library worth asking.</span>
            <span>Built to keep the evidence close.</span>
          </footer>
        </div>
      </main>
      <aside
        ref={readerRef}
        className="kw-reader"
        aria-labelledby="source-reader-title"
        hidden={!reader}
        tabIndex={-1}
        onKeyDown={(event) => {
          if (event.key === "Escape") {
            event.preventDefault();
            closeReader();
          }
        }}
      >
        {reader && (
          <>
            <header>
              <div>
                <span className="kw-eyebrow">SOURCE DOCUMENT</span>
                <h2 id="source-reader-title">{reader.filename}</h2>
                <span>
                  {formatFileSize(reader.size_bytes)} · {reader.chunk_count}{" "}
                  indexed chunks
                </span>
              </div>
              <button aria-label="Close source document" onClick={closeReader}>
                <Icon name="x" size={22} />
              </button>
            </header>
            <div className="kw-reader-content">
              {reader.text
                .split(/\n\n+/)
                .map((paragraph, index) =>
                  paragraph.startsWith("#") ? (
                    <h3 key={index}>{paragraph.replace(/^#+\s*/, "")}</h3>
                  ) : (
                    <p key={index}>{paragraph}</p>
                  ),
                )}
            </div>
            <footer>
              <Icon name="check" size={15} />
              Original source text. Verify the answer against this document.
            </footer>
          </>
        )}
      </aside>
    </div>
  );
}
