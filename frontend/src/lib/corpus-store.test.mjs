import assert from "node:assert/strict";
import { test } from "node:test";
import {
  parseStoredCorpus,
  readCorpusSnapshot,
  serverCorpusSnapshot,
  subscribeCorpus,
  writeCorpusSnapshot,
} from "./corpus-store.ts";

const source = {
  document_id: "doc_example",
  filename: "policy.md",
  extension: ".md",
  size_bytes: 12,
  chunk_count: 1,
  text: "A policy.",
};

test("stored corpora distinguish an intentionally empty library from an invalid cache", () => {
  assert.deepEqual(parseStoredCorpus("[]"), []);
  assert.deepEqual(parseStoredCorpus(JSON.stringify([source])), [source]);
  for (const raw of [
    null,
    "invalid JSON",
    "{}",
    "[null]",
    JSON.stringify([{ ...source, size_bytes: "12" }]),
    JSON.stringify(Array(11).fill(source)),
  ]) {
    assert.equal(parseStoredCorpus(raw), null);
  }
  assert.equal(serverCorpusSnapshot(), null);
});

test("corpus edits notify this tab, survive storage failures, and synchronize with other tabs", () => {
  const target = new EventTarget();
  const values = new Map();
  let storageFails = false;
  const previousWindow = globalThis.window;
  globalThis.window = {
    localStorage: {
      getItem: (key) => values.get(key) ?? null,
      setItem: (key, value) => {
        if (storageFails) throw new Error("Storage full");
        values.set(key, value);
      },
    },
    addEventListener: target.addEventListener.bind(target),
    removeEventListener: target.removeEventListener.bind(target),
    dispatchEvent: target.dispatchEvent.bind(target),
  };
  let changes = 0;
  const unsubscribe = subscribeCorpus(() => changes++);
  try {
    assert.equal(readCorpusSnapshot(), null);
    writeCorpusSnapshot([source]);
    assert.equal(changes, 1);
    assert.deepEqual(parseStoredCorpus(readCorpusSnapshot()), [source]);
    storageFails = true;
    writeCorpusSnapshot([]);
    assert.equal(changes, 2);
    assert.deepEqual(parseStoredCorpus(readCorpusSnapshot()), []);
    const storageEvent = new Event("storage");
    Object.defineProperty(storageEvent, "key", { value: "knowwise-corpus-v1" });
    target.dispatchEvent(storageEvent);
    assert.equal(changes, 3);
    assert.deepEqual(parseStoredCorpus(readCorpusSnapshot()), [source]);
    unsubscribe();
    target.dispatchEvent(storageEvent);
    assert.equal(changes, 3);
  } finally {
    unsubscribe();
    globalThis.window = previousWindow;
  }
});
