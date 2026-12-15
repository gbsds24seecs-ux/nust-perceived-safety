// Picks which photos one rater sees. Runs in the browser and in Node (tests).
// Rules: at most one photo per location per rater; day and night split evenly;
// each (zone, time of day) group contributes in proportion to its size;
// 2 attention checks inserted away from the start and end.
(function (root) {
  'use strict';

  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function seedFromString(s) {
    let h = 2166136261 >>> 0;
    for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619) >>> 0; }
    return h;
  }

  function shuffle(arr, rng) {
    const a = arr.slice();
    for (let i = a.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const t = a[i]; a[i] = a[j]; a[j] = t;
    }
    return a;
  }

  // Largest-remainder split of `total` across groups in proportion to `sizes`.
  function proportional(total, sizes) {
    const sum = sizes.reduce((x, y) => x + y, 0);
    if (sum === 0) return sizes.map(() => 0);
    const raw = sizes.map(s => total * s / sum);
    const out = raw.map(Math.floor);
    let left = total - out.reduce((x, y) => x + y, 0);
    const order = raw.map((r, i) => [r - Math.floor(r), i]).sort((p, q) => q[0] - p[0]);
    for (let k = 0; k < order.length && left > 0; k++, left--) out[order[k][1]]++;
    return out;
  }

  // Steps:
  // 1. Group images by location (a paired location has a day and a night image).
  // 2. Zone quotas in proportion to each zone's number of images.
  // 3. Within a zone, split the quota across day-only, night-only and paired locations in
  //    proportion to their images (pairs count twice), with randomized rounding, and draw at
  //    random inside each class. A global correction moves single slots between day and night
  //    so the paired locations can make the rater's split even. Every image keeps roughly the
  //    same chance of being shown.
  // 4. Single-photo locations show their only photo; paired locations show the version
  //    that brings the rater closest to an even day/night split, ties broken at random.
  //    A rater therefore never sees both photos of the same spot.
  function allocate(images, nWanted, seedStr, attention) {
    const rng = mulberry32(seedFromString(seedStr));
    const byLoc = new Map();
    for (const im of images) {
      if (!byLoc.has(im.loc)) byLoc.set(im.loc, { loc: im.loc, zone: im.zone, imgs: {} });
      byLoc.get(im.loc).imgs[im.tod] = im;
    }
    const locs = Array.from(byLoc.values()).sort((a, b) => (a.loc < b.loc ? -1 : 1));
    const n = Math.min(nWanted, locs.length);

    const zones = Array.from(new Set(locs.map(l => l.zone))).sort();
    const imgsPerZone = zones.map(z => locs.filter(l => l.zone === z).reduce((s, l) => s + Object.keys(l.imgs).length, 0));
    const locsPerZone = zones.map(z => locs.filter(l => l.zone === z).length);
    let quotas = proportional(n, imgsPerZone).map((q, k) => Math.min(q, locsPerZone[k]));
    let short = n - quotas.reduce((s, q) => s + q, 0);
    for (let k = 0; short > 0 && k < zones.length * n; k++) {
      const z = k % zones.length;
      if (quotas[z] < locsPerZone[z]) { quotas[z]++; short--; }
    }

    const cls = zones.map(z => {
      const zl = locs.filter(l => l.zone === z);
      return {
        D: zl.filter(l => l.imgs.day && !l.imgs.night),
        N: zl.filter(l => l.imgs.night && !l.imgs.day),
        P: zl.filter(l => l.imgs.day && l.imgs.night)
      };
    });
    const take = cls.map((c, zi) => {
      // randomized rounding (systematic sampling): each class gets its exact expected share on average
      const sz = [c.D.length, c.N.length, 2 * c.P.length], sum = sz[0] + sz[1] + sz[2];
      const raw = sz.map(x => (sum ? quotas[zi] * x / sum : 0));
      const t = raw.map(Math.floor);
      let cum = rng();
      for (let k = 0; k < 3; k++) { const f = raw[k] - t[k]; const before = Math.floor(cum); cum += f; if (Math.floor(cum) > before) t[k]++; }
      const cap = [c.D.length, c.N.length, c.P.length];
      let spill = 0;
      for (let k = 0; k < 3; k++) { if (t[k] > cap[k]) { spill += t[k] - cap[k]; t[k] = cap[k]; } }
      for (let k = 0; spill > 0 && k < 9; k++) { const j = k % 3; if (t[j] < cap[j]) { t[j]++; spill--; } }
      return t;
    });
    const totD = () => take.reduce((s, t) => s + t[0], 0);
    const totN = () => take.reduce((s, t) => s + t[1], 0);
    const totP = () => take.reduce((s, t) => s + t[2], 0);
    for (let guard = 0; guard < 4 * n && Math.abs(totD() - totN()) > 1; guard++) {
      const needDay = totD() < totN();
      const order = shuffle(zones.map((_, i) => i), rng);
      let moved = false;
      for (const zi of order) {
        const t = take[zi], c = cls[zi];
        if (needDay && t[1] > 0 && t[0] < c.D.length) { t[1]--; t[0]++; moved = true; break; }
        if (!needDay && t[0] > 0 && t[1] < c.N.length) { t[0]--; t[1]++; moved = true; break; }
      }
      if (!moved) break;
    }
    let chosen = [];
    cls.forEach((c, zi) => {
      ['D', 'N', 'P'].forEach((k, j) => {
        chosen = chosen.concat(shuffle(c[k].slice(), rng).slice(0, take[zi][j]));
      });
    });
    chosen = shuffle(chosen, rng);

    const fixed = chosen.filter(l => !(l.imgs.day && l.imgs.night));
    const flex = chosen.filter(l => l.imgs.day && l.imgs.night);
    let nDay = fixed.filter(l => l.imgs.day).length;
    let nNight = fixed.length - nDay;
    const picked = fixed.map(l => l.imgs.day || l.imgs.night);
    for (const l of flex) {
      let tod;
      if (nDay < nNight) tod = 'day';
      else if (nNight < nDay) tod = 'night';
      else tod = rng() < 0.5 ? 'day' : 'night';
      if (tod === 'day') nDay++; else nNight++;
      picked.push(l.imgs[tod]);
    }

    const seq = shuffle(picked, rng).map(im => ({ id: im.id, src: im.src, ac: 0 }));
    const acs = (attention || []).slice(0, 2);
    if (acs.length && seq.length >= 8) {
      const third = Math.floor(seq.length / 3);
      const p1 = 3 + Math.floor(rng() * Math.max(1, third - 3));
      const p2 = third + 2 + Math.floor(rng() * Math.max(1, seq.length - third - 5));
      const items = acs.map(a => ({ id: a.id, src: a.src, ac: 1, expect: a.expect }));
      seq.splice(Math.max(p1, p2), 0, items[1] || items[0]);
      seq.splice(Math.min(p1, p2), 0, items[0]);
    }
    return seq;
  }

  const api = { allocate, mulberry32, seedFromString, shuffle, proportional };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.Allocation = api;
})(typeof window !== 'undefined' ? window : globalThis);
