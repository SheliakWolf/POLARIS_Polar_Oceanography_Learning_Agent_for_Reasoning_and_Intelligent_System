'use strict';
// Only a JSON query on stdin. The snapshot contains data, never executable code.
const fs = require('node:fs');
const createSearch = require('./m5_engine');
const {query, wide} = JSON.parse(fs.readFileSync(0, 'utf8'));
const db = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const api = createSearch(db);
const {parsed, main, more} = api.search(query, {scope: wide ? 'wide' : ''});

function entry(row) {
  const p = row.p;
  const support = api.support(row, parsed);
  const lines = new Map();
  for (const idx of support.ids.slice(0, 2)) {
    const [line, text] = p.proof[idx];
    if (!lines.has(line)) lines.set(line, text.slice(0, 750));
  }
  return {
    id: p.id, sha: p.sha, label: row.label, hint: !!row.tier,
    match: support.display, types: support.types, lines: [...lines],
    wide: row.links.some(link => link.broad),
  };
}
process.stdout.write(JSON.stringify({
  parsed, total: db.papers.length, hits: main.concat(more).map(entry),
}));
