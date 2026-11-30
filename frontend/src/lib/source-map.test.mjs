import assert from "node:assert/strict";
import { test } from "node:test";
import { connectSources } from "./source-map.ts";

const source = (id, text) => ({
  document_id: id,
  filename: `${id}.md`,
  text,
  extension: ".md",
  chunk_count: 1,
  size_bytes: text.length,
});
test("atlas connections represent real shared keywords and exclude demo boilerplate", () => {
  assert.deepEqual(
    connectSources([
      source("a", "Illustrative demo company sample data."),
      source("b", "Illustrative demo company sample data."),
    ]),
    [],
  );
  const links = connectSources([
    source("a", "Encryption approval encryption."),
    source("b", "Encryption approval review."),
    source("c", "Cobalt orbit telescope."),
  ]);
  assert.equal(links.length, 1);
  assert.deepEqual(links[0].terms, ["approval", "encryption"]);
  assert.equal(links[0].similarity, 2 / 3);
  assert.equal(links[0].from, "a");
  assert.equal(links[0].to, "b");
});
test("empty and single-source atlases have no invented edges", () => {
  assert.deepEqual(connectSources([]), []);
  assert.deepEqual(
    connectSources([source("only", "Encryption approval.")]),
    [],
  );
});
