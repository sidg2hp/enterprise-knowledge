import type { CorpusSource } from "./corpus-store";

const ignored = new Set(
  "the and for that this with from into they their then than these those have has are was were will would should may can must not our your its about after before through each only same more most work company illustrative fictional demo sample data document documents markdown policy text".split(
    " ",
  ),
);
export type SourceConnection = {
  from: string;
  to: string;
  terms: string[];
  similarity: number;
};

/** A transparent lexical view of the uploaded corpus, independent of model confidence. */
export function connectSources(sources: CorpusSource[]): SourceConnection[] {
  const terms = sources.map(
    (source) =>
      new Set(
        (source.text.toLowerCase().match(/[a-z]{3,}/g) ?? []).filter(
          (term) => !ignored.has(term),
        ),
      ),
  );
  const links: SourceConnection[] = [];
  for (let first = 0; first < sources.length; first++) {
    for (let second = first + 1; second < sources.length; second++) {
      const shared = [...terms[first]]
        .filter((term) => terms[second].has(term))
        .sort();
      if (shared.length === 0) continue;
      links.push({
        from: sources[first].document_id,
        to: sources[second].document_id,
        terms: shared,
        similarity:
          shared.length / new Set([...terms[first], ...terms[second]]).size,
      });
    }
  }
  return links.sort(
    (a, b) =>
      b.similarity - a.similarity ||
      a.from.localeCompare(b.from) ||
      a.to.localeCompare(b.to),
  );
}
