// node tests/test_allocation.js  -> exits 1 on failure
// Checks the browser allocation on the current manifest and on a synthetic 500-photo campus.
const path = require('path');
const A = require(path.join(__dirname, '..', 'survey', 'allocation.js'));
const att = [{ id: 'AC1', src: 'a', expect: 2 }, { id: 'AC2', src: 'b', expect: 4 }];
let fail = 0;
const check = (ok, msg) => { console.log((ok ? 'PASS ' : 'FAIL ') + msg); if (!ok) fail++; };

function synthetic() {
  // 500 photos: 200 paired locations + 100 single (50 day, 50 night), uneven zones
  const imgs = []; const zs = ['Z1', 'Z2', 'Z3', 'Z4', 'Z5', 'Z6']; const w = [0.2, 0.2, 0.12, 0.18, 0.12, 0.18];
  let k = 0;
  const zoneOf = i => { let c = 0; for (let z = 0; z < 6; z++) { c += w[z]; if (i / 300 < c) return zs[z]; } return 'Z6'; };
  for (let i = 0; i < 300; i++) {
    const loc = 'loc' + i, zone = zoneOf(i);
    const tods = i < 200 ? ['day', 'night'] : (i < 250 ? ['day'] : ['night']);
    for (const t of tods) imgs.push({ id: 'im' + (k++), loc, zone, tod: t, src: '' });
  }
  return imgs;
}

function run(name, images, per, raters) {
  const loc = Object.fromEntries(images.map(i => [i.id, i]));
  const cnt = Object.fromEntries(images.map(i => [i.id, 0]));
  let clash = 0, acBad = 0, maxImb = 0, wrongN = 0;
  const nLocs = new Set(images.map(i => i.loc)).size;
  for (let r = 0; r < raters; r++) {
    const s = A.allocate(images, per, name + r, att);
    const ph = s.filter(x => !x.ac);
    if (s.filter(x => x.ac).length !== 2) acBad++;
    if (ph.length !== Math.min(per, nLocs)) wrongN++;
    const seen = new Set();
    let d = 0;
    for (const x of ph) { const im = loc[x.id]; if (seen.has(im.loc)) clash++; seen.add(im.loc); cnt[x.id]++; if (im.tod === 'day') d++; }
    maxImb = Math.max(maxImb, Math.abs(2 * d - ph.length));
  }
  const v = Object.values(cnt); const mean = v.reduce((a, b) => a + b, 0) / v.length;
  console.log(`\n${name}: ${images.length} images, ${nLocs} locations, ${per} per rater, ${raters} raters`);
  check(clash === 0, `no rater sees both photos of one spot (clashes ${clash})`);
  check(acBad === 0, `every rater gets exactly 2 attention checks`);
  check(wrongN === 0, `every rater gets min(per, locations) photos`);
  check(maxImb <= 2, `day/night split per rater within 1 of even (worst gap ${maxImb})`);
  console.log(`   ratings per image: mean ${mean.toFixed(1)}, min ${Math.min(...v)}, max ${Math.max(...v)}`);
  return { v, mean };
}

const manifest = require(path.join(__dirname, '..', 'survey', 'manifest.json'));
run('current-manifest', manifest.images, 60, 2000);
const syn = synthetic();
const res = run('synthetic-500', syn, 60, 400);
const paired = res.v.filter((_, i) => i < 400), single = res.v.filter((_, i) => i >= 400);
const pm = paired.reduce((a, b) => a + b, 0) / paired.length, sm = single.reduce((a, b) => a + b, 0) / single.length;
check(Math.abs(pm / sm - 1) < 0.15, `paired and single photos get similar coverage (paired ${pm.toFixed(1)}, single ${sm.toFixed(1)})`);
check(Math.min(...res.v) >= 20, `400 raters x 60: every image gets at least 20 ratings (min ${Math.min(...res.v)})`);
const a = JSON.stringify(A.allocate(syn, 60, 'x', att)), b = JSON.stringify(A.allocate(syn, 60, 'x', att));
check(a === b, 'same rater id gives the same sequence (resume-safe)');
process.exit(fail ? 1 : 0);
