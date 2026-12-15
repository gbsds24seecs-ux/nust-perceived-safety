// node tests/allocation_cli.js <manifest.json> <n_raters> <per_rater> [seed_prefix]
// Prints one JSON line per rater: {rid, seq:[{id, ac, expect}]} using the exact browser code.
const fs = require('fs');
const path = require('path');
const A = require(path.join(__dirname, '..', 'survey', 'allocation.js'));
const [mf, nR, per, prefix] = process.argv.slice(2);
const m = JSON.parse(fs.readFileSync(mf, 'utf8'));
const att = [{ id: 'AC1', src: 'attention/ac1.jpg', expect: 2 }, { id: 'AC2', src: 'attention/ac2.jpg', expect: 4 }];
for (let k = 0; k < Number(nR); k++) {
  const rid = (prefix || 'sim') + String(k).padStart(5, '0');
  const seq = A.allocate(m.images, Number(per), rid, att).map(s => ({ id: s.id, ac: s.ac, expect: s.expect }));
  process.stdout.write(JSON.stringify({ rid, seq }) + '\n');
}
