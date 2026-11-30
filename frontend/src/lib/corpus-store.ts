export type CorpusSource = {
  document_id: string;
  filename: string;
  extension: string;
  size_bytes: number;
  chunk_count: number;
  text: string;
};

const CACHE_KEY = "knowwise-corpus-v1";
const CHANGE_EVENT = "knowwise-corpus-changed";
// Keep edits usable in this tab even when browser storage is unavailable/full.
let memorySnapshot: string | null = null;

export function readCorpusSnapshot(): string | null {
  if (memorySnapshot !== null) return memorySnapshot;
  try {
    return window.localStorage.getItem(CACHE_KEY);
  } catch {
    return null;
  }
}

export function serverCorpusSnapshot(): null {
  return null;
}

export function parseStoredCorpus(raw: string | null): CorpusSource[] | null {
  if (raw === null) return null;
  try {
    const items: unknown = JSON.parse(raw);
    if (!Array.isArray(items) || items.length > 10) return null;
    return items.every(
      (item) =>
        item !== null &&
        typeof item === "object" &&
        typeof item.document_id === "string" &&
        typeof item.filename === "string" &&
        typeof item.text === "string" &&
        typeof item.extension === "string" &&
        Number.isSafeInteger(item.size_bytes) &&
        item.size_bytes >= 0 &&
        Number.isSafeInteger(item.chunk_count) &&
        item.chunk_count >= 0,
    )
      ? items
      : null;
  } catch {
    return null;
  }
}

export function writeCorpusSnapshot(items: CorpusSource[]): void {
  memorySnapshot = JSON.stringify(items);
  try {
    window.localStorage.setItem(CACHE_KEY, memorySnapshot);
  } catch {
    // The in-memory snapshot still notifies subscribers below.
  }
  window.dispatchEvent(new Event(CHANGE_EVENT));
}

export function subscribeCorpus(onChange: () => void): () => void {
  const onStorage = (event: StorageEvent) => {
    if (event.key === CACHE_KEY || event.key === null) {
      memorySnapshot = null;
      onChange();
    }
  };
  window.addEventListener("storage", onStorage);
  window.addEventListener(CHANGE_EVENT, onChange);
  return () => {
    window.removeEventListener("storage", onStorage);
    window.removeEventListener(CHANGE_EVENT, onChange);
  };
}
