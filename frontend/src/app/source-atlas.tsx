"use client";

import { useMemo, useState } from "react";
import type { CorpusSource } from "../lib/corpus-store";
import { connectSources } from "../lib/source-map";

function title(source: CorpusSource) {
  return source.filename
    .replace(/\.(md|txt|markdown)$/i, "")
    .replaceAll("-", " ");
}

export function SourceAtlas({
  sources,
  citedIds,
  onOpen,
}: {
  sources: CorpusSource[];
  citedIds: string[];
  onOpen: (filename: string, id: string) => void;
}) {
  const [selectedId, setSelectedId] = useState("");
  const [view, setView] = useState<"map" | "files">("map");
  const connections = useMemo(() => connectSources(sources), [sources]);
  const selected =
    sources.find((source) => source.document_id === selectedId) ?? sources[0];
  const related = connections.filter(
    (link) =>
      link.from === selected?.document_id || link.to === selected?.document_id,
  );
  const keywords = [...new Set(related.flatMap((link) => link.terms))].slice(
    0,
    6,
  );
  const nodes = sources.map((source, index) => {
    const angle =
      (index * Math.PI * 2) / Math.max(sources.length, 1) - Math.PI / 2;
    const radius =
      sources.length === 1 ? 0 : sources.length > 6 && index > 6 ? 16 : 33;
    return {
      source,
      x: 50 + Math.cos(angle) * radius * 1.1,
      y: 51 + Math.sin(angle) * radius,
    };
  });
  return (
    <section className="source-atlas" aria-label="Interactive source atlas">
      <div className="atlas-map-heading">
        <div>
          <span>THE LIVING LIBRARY</span>
          <h2>
            Nothing exists
            <br />
            in isolation.
          </h2>
          <p>Select a source to inspect its connections.</p>
        </div>
        <div className="atlas-view-controls" aria-label="Atlas view">
          <button aria-pressed={view === "map"} onClick={() => setView("map")}>
            Map
          </button>
          <button
            aria-pressed={view === "files"}
            onClick={() => setView("files")}
          >
            Files
          </button>
        </div>
      </div>
      <div className={`atlas-canvas ${view === "files" ? "files-view" : ""}`}>
        {view === "map" ? (
          <>
            <div className="atlas-orbit orbit-a" aria-hidden="true" />
            <div className="atlas-orbit orbit-b" aria-hidden="true" />
            <svg
              viewBox="0 0 100 100"
              preserveAspectRatio="none"
              aria-hidden="true"
              className="atlas-lines"
            >
              {connections.map((link) => {
                const first = nodes.find(
                  (node) => node.source.document_id === link.from,
                )!;
                const second = nodes.find(
                  (node) => node.source.document_id === link.to,
                )!;
                const active =
                  link.from === selected?.document_id ||
                  link.to === selected?.document_id;
                return (
                  <path
                    key={`${link.from}-${link.to}`}
                    className={active ? "active" : ""}
                    d={`M ${first.x} ${first.y} Q 50 51 ${second.x} ${second.y}`}
                    vectorEffect="non-scaling-stroke"
                  />
                );
              })}
            </svg>
            <span className="atlas-origin" aria-hidden="true">
              +
            </span>
            {nodes.map(({ source, x, y }, index) => (
              <button
                key={source.document_id}
                className={`atlas-node tone-${index % 4} ${selected?.document_id === source.document_id ? "selected" : ""} ${citedIds.includes(source.document_id) ? "cited" : ""}`}
                style={{ left: `${x}%`, top: `${y}%` }}
                aria-pressed={selected?.document_id === source.document_id}
                onClick={() => setSelectedId(source.document_id)}
              >
                <span className="atlas-node-glyph" aria-hidden="true">
                  <svg viewBox="0 0 24 28" fill="none">
                    <path d="M4 2h10l6 6v18H4V2Z" stroke="currentColor" />
                    <path d="M14 2v7h6M8 14h8M8 18h8" stroke="currentColor" />
                  </svg>
                </span>
                <strong>{title(source)}</strong>
                <small>
                  {source.chunk_count} chunks{" "}
                  {citedIds.includes(source.document_id) ? "· cited" : ""}
                </small>
              </button>
            ))}
          </>
        ) : (
          <div className="atlas-file-view">
            {sources.map((source, index) => (
              <button
                key={source.document_id}
                onClick={() => setSelectedId(source.document_id)}
                aria-pressed={selected?.document_id === source.document_id}
              >
                <span className={`atlas-file-dot tone-${index % 4}`} />
                <span>{source.filename}</span>
                <small>{source.chunk_count} chunks</small>
              </button>
            ))}
          </div>
        )}
        {!sources.length && (
          <div className="atlas-unmapped">
            <p>Your next connection starts here.</p>
            <span>Add a source document to populate the atlas.</span>
          </div>
        )}
        <div className="atlas-map-legend">
          <span>{sources.length} sources</span>
          <i />
          <span>{connections.length} keyword connections</span>
        </div>
      </div>
      <aside className="atlas-selection" aria-live="polite">
        <span className="atlas-selection-label">IN FOCUS</span>
        {selected ? (
          <>
            <h3>{title(selected)}</h3>
            <p>
              {selected.text
                .replace(/^#.*\n/, "")
                .trim()
                .slice(0, 125)}
              {selected.text.length > 125 ? "…" : ""}
            </p>
            <div className="atlas-terms">
              <span>SHARED LANGUAGE</span>
              {keywords.length ? (
                <div>
                  {keywords.map((word) => (
                    <b key={word}>{word}</b>
                  ))}
                </div>
              ) : (
                <p>No shared keywords with other sources yet.</p>
              )}
            </div>
            <button
              className="atlas-open-source"
              onClick={() => onOpen(selected.filename, selected.document_id)}
            >
              Read original source
            </button>
          </>
        ) : (
          <p>Upload a document or restore the sample library to begin.</p>
        )}
        <small>
          Connections show exact shared keywords. They aren’t semantic
          similarity or model confidence scores.
        </small>
      </aside>
    </section>
  );
}
