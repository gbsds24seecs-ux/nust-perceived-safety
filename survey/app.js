(() => {
  'use strict';
  const C = window.SURVEY_CONFIG;
  const qs = new URLSearchParams(location.search);
  const MODE = (C.LIVE && qs.get('test') !== '1') ? 'live' : 'test';
  const FORM = MODE === 'live' ? C.FORM_LIVE : C.FORM_TEST;
  const SIM = MODE === 'test' && qs.get('sim') === '1';
  const KEY = 'nustsafety_w' + C.WAVE + '_' + MODE;
  const $ = id => document.getElementById(id);

  let S = null;          // rater state, persisted in localStorage
  let manifest = null;
  let t0 = 0, hiddenDuring = 0, busy = true;

  // ---------- storage ----------
  function store() { try { localStorage.setItem(KEY, JSON.stringify(S)); } catch (e) { /* private mode: state lives in memory */ } }
  function loadState() { try { const t = localStorage.getItem(KEY); return t ? JSON.parse(t) : null; } catch (e) { return null; } }
  function newId() {
    const a = new Uint8Array(8); crypto.getRandomValues(a);
    return Array.from(a, b => b.toString(16).padStart(2, '0')).join('');
  }

  // ---------- screens ----------
  function show(id) {
    document.querySelectorAll('.screen').forEach(s => { s.hidden = (s.id !== id); });
    window.scrollTo(0, 0);
  }

  // ---------- sending ----------
  // One snapshot = everything this rater has done so far. The parser keeps the latest per rater.
  function payload(done) {
    return JSON.stringify({ v: 1, m: MODE, rid: S.rid, g: S.g, c: 1, w: C.WAVE, pv: C.PAGE_VERSION,
      mv: S.mv, done: done ? 1 : 0, n: S.r.length, r: S.r });
  }
  function save(done) {
    if (!FORM.url || !FORM.entry) { console.warn('[survey] no form configured; snapshot not sent'); return Promise.resolve(); }
    const body = new URLSearchParams();
    body.append(FORM.entry, payload(done));
    S.savedN = S.r.length; store();
    const text = body.toString();
    return fetch(FORM.url, { method: 'POST', mode: 'no-cors', body: text,
      headers: { 'Content-Type': 'application/x-www-form-urlencoded' }, keepalive: text.length < 60000 })
      .then(() => console.log('[survey] snapshot sent', S.r.length, done ? 'final' : ''))
      .catch(err => { console.warn('[survey] send failed', err); S.savedN = 0; store(); });
  }

  // ---------- rating loop ----------
  function setButtons(on) { document.querySelectorAll('.rate').forEach(b => { b.disabled = !on; }); }

  function preload(k) { const it = S.seq[k]; if (it) { const im = new Image(); im.src = it.src; } }

  function showItem() {
    const it = S.seq[S.i];
    busy = true; setButtons(false);
    $('err').hidden = true;
    $('count').textContent = (S.i + 1) + ' of ' + S.seq.length;
    $('bar').style.width = (100 * S.i / S.seq.length) + '%';
    const photo = $('photo');
    photo.classList.add('loading');
    const im = new Image();
    im.src = it.src;
    im.decode().then(() => {
      photo.src = it.src;
      // two frames so the photo is actually painted before the clock starts
      requestAnimationFrame(() => requestAnimationFrame(() => {
        photo.classList.remove('loading');
        t0 = performance.now();
        hiddenDuring = document.hidden ? 1 : 0;
        busy = false; setButtons(true);
        preload(S.i + 1); preload(S.i + 2);
        if (SIM) setTimeout(simAnswer, 150 + Math.random() * 400);
      }));
    }).catch(() => { $('err').hidden = false; });
  }

  function rate(v) {
    if (busy) return;
    busy = true; setButtons(false);
    const it = S.seq[S.i];
    const ap = it.ac ? (v === it.expect ? 1 : 0) : '';
    // [image_id, rating, response_ms (not recorded since 12 Dec 2026: always null), position, is_attention_check, attention_passed, tab_hidden]
    S.r.push([it.id, v, null, S.i + 1, it.ac ? 1 : 0, ap, hiddenDuring]);
    S.i++; store();
    if (S.i >= S.seq.length) {
      S.done = true; store();
      $('bar').style.width = '100%';
      save(true).then(() => show('s-done'));
      show('s-done');
      return;
    }
    if (S.r.length - (S.savedN || 0) >= C.SAVE_EVERY) save(false);
    showItem();
  }

  function simAnswer() {
    const it = S.seq[S.i];
    rate(it.ac ? it.expect : 1 + Math.floor(Math.random() * 5));
  }

  // ---------- start ----------
  function begin() {
    S.seq = Allocation.allocate(manifest.images, C.PER_RATER, S.rid, C.ATTENTION);
    S.i = 0; S.r = []; S.savedN = 0; store();
    show('s-rate'); showItem();
  }

  function wire() {
    $('consent-yes').onclick = () => { show('s-gender'); };
    $('consent-no').onclick = () => { show('s-declined'); };
    document.querySelectorAll('input[name=gender]').forEach(r => { r.onchange = () => { $('gender-next').disabled = false; }; });
    $('gender-next').onclick = () => {
      const g = document.querySelector('input[name=gender]:checked');
      if (!g) return;
      S = { rid: newId(), g: g.value, mv: manifest.version, done: false };
      store(); show('s-instr');
    };
    $('instr-start').onclick = begin;
    $('resume').onclick = () => { show('s-rate'); showItem(); };
    $('retry').onclick = showItem;
    document.querySelectorAll('.rate').forEach(b => { b.onclick = () => rate(Number(b.dataset.v)); });
    document.addEventListener('keydown', e => {
      if (!$('s-rate').hidden && e.key >= '1' && e.key <= '5') rate(Number(e.key));
    });
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) {
        hiddenDuring = 1;
        if (S && S.r && S.r.length > (S.savedN || 0) && !S.done) save(false);
      }
    });
  }

  function init() {
    if (C.CLOSED && MODE !== 'test') {
      // Survey closed (14 Dec 2026): show a message instead of the survey.
      document.body.innerHTML = '<main style="max-width:560px;margin:15vh auto;padding:0 20px;font-family:system-ui,sans-serif;text-align:center">' +
        '<h1 style="font-size:1.6em">This survey is now closed</h1>' +
        '<p>Thank you to everyone who took part. We are no longer collecting responses.</p></main>';
      return;
    }
    if (MODE === 'test') $('testbanner').hidden = false;
    if (C.CONTACT) $('contact').textContent = C.CONTACT;
    wire();
    fetch('manifest.json', { cache: 'no-store' }).then(r => r.json()).then(m => {
      manifest = m;
      const prev = loadState();
      if (prev && prev.mv === m.version) {
        S = prev;
        if (S.done) { show('s-done'); return; }
        if (S.seq && S.i > 0) { show('s-resume'); return; }
        if (S.seq) { show('s-rate'); showItem(); return; }
      }
      S = null;
      show('s-consent');
      if (SIM) { $('consent-yes').click(); document.querySelector('input[value=' + (Math.random() < 0.5 ? 'woman' : 'man') + ']').click(); $('gender-next').click(); $('instr-start').click(); }
    }).catch(() => { $('loadfail').hidden = false; });
  }

  document.addEventListener('DOMContentLoaded', init);
})();
