/* Virtual DJ frontend. Plain JS, no build step. */
'use strict';

const $ = (id) => document.getElementById(id);
const api = async (path, options = {}) => {
  const res = await fetch(path, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  });
  if (!res.ok) {
    // FastAPI failures carry {"detail": ...}. These sentences now reach the user
    // in a toast, so surface the detail itself, not the JSON envelope.
    const body = await res.text();
    let detail = body;
    try {
      const parsed = JSON.parse(body);
      detail = parsed?.detail ?? parsed?.error ?? body;
      if (Array.isArray(detail)) {
        detail = detail.map((d) => d?.msg || JSON.stringify(d)).join('; ');
      }
    } catch { /* not JSON: keep the raw text */ }
    throw new Error(`${res.status}: ${detail}`);
  }
  return res.status === 204 ? null : res.json();
};

const state = {
  config: null,
  selected: new Set(),
  activeGenres: new Set(),
  activeDecades: new Set(),
  programData: null,
  tracks: [],
  playing: false,
  paused: false,
};

// Handles of the two self-recursive pollers. They exist so a poller is started
// at most once (see startLoudnessPoll/startScanPoll).
let scanPoll = null;
let loudnessPoll = null;

// Transient feedback for every action. A save/apply used to be a silent no-op
// from the user's chair: the numbers looked the same either way and the only
// signal was an `alert()` on failure (blocking, and dismissed without a trace).
// `toast()` is the one place that draws that signal: a line per action, gone in
// a few seconds, click to dismiss.
const TOAST_MAX = 4;          // a burst of clicks must not cover the page
const TOAST_MS = 3200;        // success/informational
const TOAST_ERR_MS = 8000;    // failures stay long enough to read

function toast(message, kind = 'ok', ms = null) {
  const host = $('toasts');
  if (!host) return null;     // no container: never break the action itself
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  // textContent, never innerHTML: messages carry server text (error bodies).
  el.textContent = message;
  el.title = 'click to dismiss';
  el.onclick = () => el.remove();
  host.appendChild(el);
  while (host.children.length > TOAST_MAX) host.firstElementChild.remove();
  const life = ms === null ? (kind === 'err' ? TOAST_ERR_MS : TOAST_MS) : ms;
  setTimeout(() => {
    el.classList.add('out');
    setTimeout(() => el.remove(), 220);
  }, life);
  return el;
}

// Run a mutating action, reporting BOTH outcomes through `toast`. Without this a
// failed save (or a rejected POST) was a silent no-op: the UI kept showing the
// old values and the user had no way to tell the change never landed. `done` is
// the success wording ("Programs saved") so the line names the outcome, not the
// button that was pressed.
async function act(label, fn, done = null) {
  try {
    const result = await fn();
    toast(done || `${label} ✓`);
    return result;
  } catch (e) {
    toast(`${label} failed: ${e.message}`, 'err');
    return null;
  }
}

// Refreshing the config after a save must not become an unhandled rejection.
const refreshConfig = () =>
  loadConfig().catch((e) => console.warn('config reload failed:', e));

// The DJ cadence label. "never" ONLY when both bounds are 0: config.randint_range
// swaps and clamps a mis-set pair, so min=2/max=0 rolls 0..2 tracks — the label
// must describe what the station does, not what the fields look like.
const talkRangeLabel = (tmin, tmax) => (tmin === 0 && tmax === 0)
  ? 'never'
  : `${Math.min(tmin, tmax)}–${Math.max(tmin, tmax)}`;

const fmtTime = (s) => {
  if (!s && s !== 0) return '0:00';
  const m = Math.floor(s / 60);
  return `${m}:${String(Math.floor(s % 60)).padStart(2, '0')}`;
};

// Loudness figures for the library list. gain_db is null until the track has
// been measured (the background analyzer normally gets there first; a track
// that reaches the air unmeasured is measured before it plays), so null must
// render as "pending", never as "0 dB".
const fmtGain = (g) => {
  const n = Number(g);
  if (!Number.isFinite(n) || g === null) return '–';
  return `${n > 0 ? '+' : ''}${n.toFixed(1)} dB`;
};
const fmtLufs = (v) => {
  const n = Number(v);
  return Number.isFinite(n) && v !== null ? `${n.toFixed(1)} LUFS` : 'not measured';
};
const fmtEta = (sec) => {
  const m = Math.max(0, Math.round(sec / 60));
  return m >= 60 ? `${Math.floor(m / 60)}h ${m % 60}m` : `${m}m`;
};
const fmtNum = (n) => Number(n || 0).toLocaleString();

/* ---------- audio player ---------- */

// The Listen button drives ONE element at a time; `audio` is that element, so
// it is also the "we are listening" flag.
let audio = null;
// Cleanup handles for the Media Source path (see startMse): the fetch to
// abort, the pruning timer, the object URL to revoke.
let mse = null;

// Keep the buffer this far ahead of the play head, and this much behind it.
// The stream arrives in real time with the server's own 3 s cushion, so the
// first only bites when the element stalls: without it a stalled player would
// pull minutes into memory. 6 s keeps a few seconds of slack against network
// jitter while leaving the listener close to live (measured: 9.5 s behind live
// with 12 s, ~5 s with 6 s).
const AHEAD_S = 6;
const BEHIND_S = 30;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// The MediaSource mime this browser accepts for raw MP3 frames, or '' when it
// has none (then the element fetches the stream itself, the old way).
function mp3Mime() {
  if (!window.MediaSource) return '';
  for (const mime of ['audio/mpeg; codecs="mp3"', 'audio/mpeg']) {
    if (MediaSource.isTypeSupported(mime)) return mime;
  }
  return '';
}

function bufferedAhead(el) {
  const b = el.buffered;
  return b.length ? b.end(b.length - 1) - el.currentTime : 0;
}

// One operation at a time on a SourceBuffer. `appendBuffer` and `remove` may
// not overlap: calling appendBuffer while the buffer is updating throws
// InvalidStateError, which used to reject the feed loop and silently kill
// playback (the button just flipped back to Listen) as soon as the pruning
// timer fired near an append. Serialising both through one promise chain makes
// that impossible, whichever fires first.
function sbQueue(sb) {
  let chain = Promise.resolve();
  const run = (fn) => {
    const next = chain.then(fn);
    chain = next.then(() => {}, () => {});  // a failed op must not break the chain
    return next;
  };
  const op = (start, failMessage) => run(() => new Promise((resolve, reject) => {
    const off = () => {
      sb.removeEventListener('updateend', done);
      sb.removeEventListener('error', fail);
    };
    const done = () => { off(); resolve(); };
    const fail = () => { off(); reject(new Error(failMessage)); };
    sb.addEventListener('updateend', done);
    sb.addEventListener('error', fail);
    try { start(); } catch (err) { off(); reject(err); }
  }));
  return {
    append: (data) => op(() => sb.appendBuffer(data), 'media buffer rejected the stream'),
    prune: (from, to) => op(() => sb.remove(from, to), 'media buffer rejected the prune'),
  };
}

function releaseMse() {
  if (!mse) return;
  clearInterval(mse.timer);
  try { mse.ctrl.abort(); } catch (e) { /* already done */ }
  if (mse.objectUrl) URL.revokeObjectURL(mse.objectUrl);
  mse = null;
}

// Play the stream through Media Source Extensions: a SourceBuffer we feed from
// one fetch, instead of a URL the element's own loader reads.
//
// Why this exists: /stream.mp3 is open ended (no Content-Length), and Chrome
// and Edge 159+ refuse to initialise the demuxer for such an MP3 until ~1 MiB
// has arrived — 45-60 s at 128 kbps. Until then `play()` stays pending: the
// button never says Stop and the listener hears nothing for a minute even
// though the bytes are flowing (upstream Chromium regression, Edge
// 159.0.4402.72+ / Chrome 161 — WebView2Feedback #5858, crbug 599011115; the
// same reports name MSE as the workaround, where playback starts in ~0.3 s).
async function startMse(el, url, mime) {
  const ctrl = new AbortController();
  const source = new MediaSource();
  const objectUrl = URL.createObjectURL(source);
  mse = { ctrl, objectUrl, timer: null };
  el.src = objectUrl;
  await new Promise((resolve, reject) => {
    // Bounded: if sourceopen never fires the promise used to hang forever, so
    // play() was never called and the click looked like a complete no-op.
    const timer = setTimeout(
      () => reject(new Error('the media source never opened')), 4000);
    source.addEventListener('sourceopen', () => { clearTimeout(timer); resolve(); },
      { once: true });
    ctrl.signal.addEventListener('abort', () => {
      clearTimeout(timer);
      reject(new Error('stopped'));
    }, { once: true });
  });
  const sb = source.addSourceBuffer(mime);
  const ops = sbQueue(sb);
  // Drop what has been played so a station running for days does not keep its
  // whole history in memory. The prune goes through the same queue as the
  // appends, so it can never collide with one.
  mse.timer = setInterval(() => {
    if (ctrl.signal.aborted || !sb.buffered.length) return;
    const cut = el.currentTime - BEHIND_S;
    if (cut > 5 && sb.buffered.start(0) < cut) ops.prune(0, cut).catch(() => {});
  }, 10000);

  const resp = await fetch(url, { signal: ctrl.signal, cache: 'no-store' });
  if (!resp.ok || !resp.body) throw new Error(`the stream answered ${resp.status}`);
  const reader = resp.body.getReader();
  (async () => {
    try {
      while (!ctrl.signal.aborted) {
        // Backpressure is the play head: while the element stalls the buffer
        // fills to AHEAD_S and the fetch waits, so nothing piles up and the
        // play head can never end up minutes behind live.
        if (bufferedAhead(el) > AHEAD_S) { await sleep(250); continue; }
        const { value, done } = await reader.read();
        if (done) break;
        if (value && value.length) await ops.append(value);
      }
    } catch (err) {
      // Falls through to the stop below with the same effect.
    }
    // The stream ended on its own (server restart, a proxy timing the long
    // response out) or the buffer failed. Either way the element is done: put
    // the button back and release the fetch, the timer and the object URL — a
    // plain `break` left it on "⏹ Stop" with everything still alive.
    if (audio === el && !ctrl.signal.aborted) {
      stopListening();
      toast('The stream ended — press Listen to reconnect', 'info');
    }
  })();
}

// Put the Listen button back to its idle state. Called when playback stops by
// itself (the stream dropped) — otherwise the button kept saying "⏹ Stop" while
// nothing was playing.
function stopListening() {
  releaseMse();
  if (audio) {
    try { audio.pause(); audio.src = ''; audio.load(); } catch (e) { /* already gone */ }
    audio = null;
  }
  state.playing = false;
  $('listen').textContent = '▶ Listen';
}

function toggleListen() {
  // `audio` is the slot: set the instant a connection is claimed, NOT when
  // play() resolves. play() only settles once the element has buffered audio,
  // which is later than the click — and every click in that window used to
  // create a SECOND element, overwrite the reference to the first, and leave it
  // playing: several copies of the same stream at once (loud), with Stop only
  // able to silence the newest one.
  if (audio) {
    stopListening();
    return;
  }
  const el = new Audio();
  audio = el;
  el.volume = $('volume').value / 100;
  el.onerror = () => { if (audio === el) stopListening(); };
  // Cache-bust so the browser opens a fresh live connection every time.
  const url = `/stream.mp3?t=${Date.now()}`;
  const mime = mp3Mime();
  const connect = mime
    ? startMse(el, url, mime).catch(() => {
        if (audio !== el) return;
        // This browser would not take the MediaSource feed (or the stream broke
        // before the first frame): let the element fetch it itself instead.
        releaseMse();
        el.src = url;
      })
    : Promise.resolve().then(() => { el.src = url; });
  connect.then(() => {
    if (audio !== el) return null;    // stopped while it was still connecting
    return el.play().then(() => {
      if (audio !== el) return;
      state.playing = true;
      $('listen').textContent = '⏹ Stop';
    });
  }).catch((err) => {
    if (audio !== el) return;
    stopListening();
    toast(`Could not start playback: ${err.message}`, 'err');
  });
}

/* ---------- live state ---------- */

// The persisted search term (filled by loadConfig); '' before the first load.
function savedSearch() {
  return document.getElementById('search')?.value.trim() || '';
}

function renderState(s) {
  $('np-kind').textContent = (s.kind || 'idle').toUpperCase();
  const prog = s.program;
  if (prog && prog.label) {
    const word = { genre: 'genre', artist: 'artist', decade: 'era' }[prog.kind] || 'set';
    $('np-program').textContent = `ON AIR · ${prog.label} (${word})`;
    $('np-program').style.display = '';
  } else {
    $('np-program').style.display = 'none';
  }
  // Who is listening (web + Icecast) and whether WE paused for lack of an
  // audience. One writer per element — a duplicate writer silently wins.
  const pres = s.listeners_detail;
  if (pres && pres.auto_paused) {
    $('listeners').textContent = 'paused — nobody listening';
    $('listeners').className = 'pill warn';
  } else if (pres) {
    const parts = [`${pres.web} web`];
    if (pres.icecast !== null && pres.icecast !== undefined) {
      parts.push(`${pres.icecast} icecast`);
    }
    $('listeners').textContent =
      `${pres.total} listener${pres.total === 1 ? '' : 's'} (${parts.join(' · ')})`;
    $('listeners').className = pres.total ? 'pill ok' : 'pill';
  } else {
    $('listeners').textContent = `${s.listeners} listener${s.listeners === 1 ? '' : 's'}`;
    $('listeners').className = 'pill';
  }
  const pnote = $('presence-note');
  if (pnote) {
    if (!pres || pres.enabled === false) {
      pnote.textContent = 'Playback runs whether or not anybody is listening.';
    } else if (pres.icecast_error) {
      // Fail-safe, made visible: an unreachable Icecast is NOT zero listeners.
      pnote.textContent = `Icecast is not answering (${pres.icecast_error}) — who is `
        + 'listening is unknown, so the music keeps playing.';
    } else if (pres.auto_paused) {
      pnote.textContent = 'Paused after the last listener left; the next connection '
        + 'starts the music again.';
    } else if (pres.armed === false) {
      // The owner pressed Resume themselves: say so, because otherwise the
      // station playing to an empty house looks like the setting not working.
      pnote.textContent = 'Playing because you resumed it (empty-house pause on hold).';
    } else if (pres.grace_left !== null && pres.grace_left !== undefined) {
      pnote.textContent = `Nobody listening — stopping in ${Math.ceil(pres.grace_left)}s.`;
    } else {
      pnote.textContent = '';
    }
  }
  const t = s.track;
  $('np-title').textContent = t ? (t.title || t.path.split('/').pop()) : '—';
  $('np-artist').textContent = t ? (t.artist || 'Unknown artist') : '';
  $('np-album').textContent = t ? [t.album, t.genre, t.year].filter(Boolean).join(' · ') : '';
  $('np-dj').textContent = s.dj_text || '—';
  // Playback stalled (files missing / library not mounted): say so loudly
  // instead of showing a silent IDLE while the queue churns.
  const warn = $('playback-warn');
  if (warn) {
    if (s.error) {
      warn.textContent = `⚠ ${s.error}`;
      warn.hidden = false;
    } else {
      warn.hidden = true;
    }
  }
  // Progress: what the server has actually broadcast of this item. It stops
  // when the audio stops, so a paused station shows a still bar — and a track
  // whose catalogue length is a bad header estimate is capped at 100% rather
  // than running past the end forever.
  const dur = Number(s.duration) || 0;
  const el = Number(s.elapsed) || 0;
  const pct = dur > 0 ? Math.min(100, (el / dur) * 100) : 0;
  $('np-bar').style.width = `${pct}%`;
  const bar = $('np-progress');
  if (bar) bar.classList.toggle('paused', !!s.paused);
  $('np-time').textContent = dur > 0
    ? `${fmtTime(el)} / ${fmtTime(dur)}${s.paused ? ' · paused' : ''}`
    : fmtTime(el);
  // Tracked so the Pause/Resume button acts on SERVER state (see its handler).
  state.paused = !!s.paused;
  $('pauseresume').textContent = s.paused ? '▶ Resume broadcast' : '⏸ Pause broadcast';
  // External-player URL (Winamp / VLC / Sonos): point at the Icecast mount
  // when delivery is enabled, otherwise the app's own stream endpoint.
  const ice = s.icecast || {};
  window.__icecast = ice;
  const link = $('stream-link');
  if (ice.enabled) {
    const host = icecastExternalHost(ice);
    const url = `${icecastScheme(ice)}://${host}:${ice.public_port}/${ice.mount}`;
    link.href = url;
    link.textContent = `Winamp/VLC: ${host}:${ice.public_port}/${ice.mount}`;
    link.title = 'Open this URL in Winamp, VLC, or any SHOUTcast/Icecast player';
    // Mirror into the Streaming card (also filled by loadIcecastStatus).
    const u = $('icecast-url');
    if (u && document.activeElement !== u) u.value = url;
  } else {
    link.href = `${location.origin}/stream.mp3`;
    link.textContent = 'stream URL';
    link.title = '';
  }
  renderIcecastFromState(s);
}

// The host external players should connect to. Defaults to the host this page
// was opened from (so Winamp/VLC on the same LAN host work), but uses the
// explicitly configured public_host when set (reverse proxy, different LAN
// hostname, public DNS, ...).
// Scheme for the external URL. Configured (icecast.public_scheme) wins; blank
// means "whatever this page was served over" — an https-fronted UI must not hand
// out a cleartext URL that mixed-content rules (and the user) would reject.
function icecastScheme(ice) {
  const configured = (ice && ice.public_scheme) || (window.__icecast && window.__icecast.public_scheme);
  if (configured) return String(configured).replace(':', '');
  return location.protocol === 'https:' ? 'https' : 'http';
}

function icecastExternalHost(ice) {
  const explicit = (ice && ice.public_host) || (window.__icecast && window.__icecast.public_host);
  if (explicit) return explicit;
  return location.hostname;
}

function renderIcecastFromState(s) {
  const ice = s.icecast || {};
  if (!ice.enabled) return;
  const u = $('icecast-url');
  if (u && document.activeElement !== u) {
    const host = icecastExternalHost(ice);
    u.value = `${icecastScheme(ice)}://${host}:${ice.public_port}/${ice.mount}`;
  }
}

async function loadIcecastStatus() {
  const status = $('icecast-status');
  const listeners = $('icecast-listeners');
  const note = $('icecast-note');
  const url = $('icecast-url');
  if (!status) return;
  try {
    const d = await api('/api/icecast/status');
    if (!d.enabled) {
      status.textContent = 'disabled';
      status.className = 'pill';
      listeners.textContent = '';
      // The card can turn it on itself now, so point at the checkbox instead of
      // sending the user to config files/.env.
      note.textContent = 'Icecast is off — tick "Stream through Icecast" and press '
        + 'Apply stream settings.';
      if (document.activeElement !== url) url.value = '(icecast disabled)';
      return;
    }
    if (d.connected) {
      status.textContent = '● live';
      status.className = 'pill ok';
      listeners.textContent = `${d.listeners} listener${d.listeners === 1 ? '' : 's'}`;
      const parts = [`Mount ${d.mount}`];
      if (d.server_name) parts.push(`on ${d.server_name}`);
      if (d.bitrate) parts.push(`${d.bitrate} kbps`);
      note.textContent = parts.join(' · ');
      if (document.activeElement !== url) {
        url.value = `${icecastScheme()}://${icecastExternalHost()}:`
          + `${icecastPublicPort()}/${d.mount.replace(/^\//, '')}`;
      }
    } else {
      status.textContent = '○ not connected';
      status.className = 'pill warn';
      listeners.textContent = '';
      note.textContent = 'App pusher not connected to Icecast — is the Icecast server running?';
    }
  } catch (e) {
    // Clear the numbers too: leaving the last good listener count and URL on
    // screen while the endpoint is down makes stale data look live.
    status.textContent = '?';
    status.className = 'pill warn';
    listeners.textContent = '';
    note.textContent = `icecast status unavailable — ${e.message}`;
  }
}

function icecastPublicPort() {
  // Pulled from the live state once available; default 8008.
  return (window.__icecast && window.__icecast.public_port) || 8008;
}

function connectWS() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.onmessage = (ev) => {
    let msg;
    try {
      msg = JSON.parse(ev.data);
    } catch (e) {
      // A malformed frame must not throw inside the handler.
      console.warn('ignoring a malformed websocket frame:', e);
      return;
    }
    if (msg.type === 'state') {
      wsRetryMs = 1000;   // a good frame means the socket is healthy again
      renderState(msg.data);
      loadQueue();
    }
  };
  // Backoff, capped: a flat 3 s retry hammered /ws forever when the handshake
  // is refused (e.g. a stale password — the server closes 1008), with nothing
  // on screen to say the live updates had stopped.
  ws.onclose = () => {
    wsRetryMs = Math.min(Math.max(wsRetryMs * 2, 2000), 30000);
    setTimeout(connectWS, wsRetryMs);
  };
  ws.onerror = () => { /* onclose follows; nothing to add */ };
}

let wsRetryMs = 1000;

/* ---------- library ---------- */

let tracksSeq = 0;

async function loadTracks(search) {
  // Monotonic request id: two quick searches (or Enter + click) could resolve
  // out of order and leave the list showing the older query's results while the
  // box showed the newer term.
  const seq = ++tracksSeq;
  const q = new URLSearchParams({ limit: '300' });
  if (search) q.set('search', search);
  if (state.activeGenres.size) q.set('genre', [...state.activeGenres].join(','));
  if (state.activeDecades.size) q.set('decades', [...state.activeDecades].join(','));
  const box = $('tracks');
  let rows;
  try {
    rows = await api(`/api/library/tracks?${q}`);
  } catch (e) {
    if (seq !== tracksSeq) return;   // a newer query owns the list now
    // Say it in the list instead of leaving the previous results looking like
    // the answer to the current search/filter.
    box.innerHTML = `<div class="meta warn">could not load tracks: ${esc(e.message)}</div>`;
    return;
  }
  if (seq !== tracksSeq) return;
  state.tracks = rows;
  box.innerHTML = '';
  for (const tr of state.tracks) {
    const div = document.createElement('div');
    div.className = 'item' + (state.selected.has(tr.id) ? ' sel' : '');
    div.innerHTML =
      `<div class="t"><div>${esc(tr.title || tr.path.split('/').pop())}</div>` +
      `<div class="a">${esc(tr.artist || 'Unknown')}</div></div>` +
      `<div class="x"><span class="${tr.gain_db === null || tr.gain_db === undefined ? 'dim' : 'gain'}"` +
      ` title="${tr.gain_db === null || tr.gain_db === undefined ? 'not measured yet — measured before it airs' : 'fixed gain applied for the whole song'}` +
      ` (${fmtLufs(tr.lufs_i)})">${fmtGain(tr.gain_db)}</span> ${fmtTime(tr.duration)}</div>`;
    div.onclick = () => {
      if (state.selected.has(tr.id)) state.selected.delete(tr.id);
      else state.selected.add(tr.id);
      div.classList.toggle('sel');
    };
    box.appendChild(div);
  }
}

const esc = (s) => String(s ?? '').replace(/[<>&"]/g,
  (c) => ({ '<': '&lt;', '>': '&gt;', '&': '&amp;', '"': '&quot;' }[c]));

async function loadGenres() {
  const genres = await api('/api/library/genres');
  const box = $('genres');
  box.innerHTML = '';
  for (const g of genres.slice(0, 120)) {
    const chip = document.createElement('div');
    chip.className = 'chip' + (state.activeGenres.has(g.genre) ? ' on' : '');
    chip.textContent = `${g.genre} (${g.n})`;
    chip.onclick = () => {
      if (state.activeGenres.has(g.genre)) state.activeGenres.delete(g.genre);
      else state.activeGenres.add(g.genre);
      chip.classList.toggle('on');
      renderDecadeNote();
    };
    box.appendChild(chip);
  }
}

async function loadDecades() {
  const data = await api('/api/library/decades');
  state.decadeData = data;
  const box = $('decades');
  if (!box) return;
  box.innerHTML = '';
  const decades = data.decades || [];
  for (const d of decades) {
    const chip = document.createElement('div');
    chip.className = 'chip' + (state.activeDecades.has(d.decade) ? ' on' : '');
    chip.textContent = `${d.decade}s (${fmtNum(d.n)})`;
    chip.onclick = () => {
      if (state.activeDecades.has(d.decade)) state.activeDecades.delete(d.decade);
      else state.activeDecades.add(d.decade);
      chip.classList.toggle('on');
      renderDecadeNote();
    };
    box.appendChild(chip);
  }
  renderDecadeNote();
}

/* Decade selection feedback: how much the selection covers, and the honest
 * caveat that a track with no usable year cannot match a decade at all. */
function renderDecadeNote() {
  const el = $('filter-note');
  const label = $('decades-label');
  const data = state.decadeData;
  const selected = [...state.activeDecades].sort((a, b) => a - b);
  if (label) {
    label.textContent = selected.length
      ? `Decades — playing ${selected.map((d) => d + 's').join(', ')}`
      : 'Decades (none selected = every decade)';
  }
  if (!el) return;
  const parts = [];
  const genres = state.activeGenres ? [...state.activeGenres] : [];
  if (genres.length) parts.push(`only ${genres.join(', ')}`);
  const artists = parseArtistList($('filter-artists') ? $('filter-artists').value : '');
  if (artists.length) parts.push(`only ${artists.join(', ')}`);
  if (selected.length) {
    parts.push(`only the ${selected.map((d) => d + 's').join(', ')}`);
    if (data && data.undated) {
      parts.push(`${fmtNum(data.undated)} track(s) have no usable year and stay `
        + 'out until the decade selection is cleared');
    }
  }
  el.textContent = parts.length ? parts.join(' · ') : 'no filter — everything in the library is queued';
}

async function loadQueue() {
  let items;
  try {
    items = await api('/api/queue?limit=40');
  } catch (e) {
    console.warn('queue reload failed:', e);
    return;
  }
  const box = $('queue');
  box.innerHTML = '';
  for (const it of items) {
    const div = document.createElement('div');
    div.className = 'item';
    div.innerHTML =
      `<div class="t"><div>${esc(it.track.title || it.track.path.split('/').pop())}` +
      `${it.dj_ready ? ' 🎙' : ''}</div>` +
      `<div class="a">${esc(it.track.artist || 'Unknown')}</div></div>` +
      `<div class="x">✕</div>`;
    div.querySelector('.x').onclick = async (e) => {
      e.stopPropagation();
      const ok = await act('Remove from queue', () => api(`/api/queue/${it.uid}`, { method: 'DELETE' }));
      if (ok !== null) loadQueue();
    };
    if (it.dj_text) div.title = it.dj_text;
    box.appendChild(div);
  }
}

async function loadHistory() {
  let rows;
  try {
    rows = await api('/api/history?limit=30');
  } catch (e) {
    console.warn('history reload failed:', e);
    return;
  }
  $('history').innerHTML = rows.map((r) =>
    `<div class="item"><div class="t"><div>${esc(r.title || '—')}</div>` +
    `<div class="a">${esc(r.artist || '')}</div></div>` +
    `<div class="x">${new Date(r.played_at * 1000).toLocaleTimeString()}</div></div>`
  ).join('');
}

async function loadPresets() {
  const presets = await api('/api/presets');
  const box = $('presets');
  box.innerHTML = '';
  for (const p of presets) {
    const div = document.createElement('div');
    div.className = 'item';
    // Two separate targets on purpose: the row used to read "apply ✕" inside
    // ONE clickable div whose handler deleted whenever its text contained ✕ —
    // which is always, so the word "apply" deleted the preset.
    div.innerHTML = `<div class="t">${esc(p.name)}</div>`
      + `<div class="x"><span class="act" data-act="apply" title="Apply this preset">apply</span>`
      + `<span class="act" data-act="del" title="Delete this preset">✕</span></div>`;
    const apply = async () => {
      // act() reports the failure: outside it a 404 (preset deleted in another
      // tab) or a rejected payload was an unhandled rejection with no feedback.
      const ok = await act('Apply preset', () => api(
        `/api/presets/${encodeURIComponent(p.name)}/apply`, { method: 'POST' }),
      `Preset "${p.name}" applied`);
      if (ok === null) return;
      await refreshConfig(); loadQueue();
    };
    div.querySelector('.t').onclick = apply;
    div.querySelector('[data-act="apply"]').onclick = apply;
    div.querySelector('[data-act="del"]').onclick = async (e) => {
      e.stopPropagation();
      const ok = await act('Delete preset', () => api(
        `/api/presets/${encodeURIComponent(p.name)}`, { method: 'DELETE' }),
      `Preset "${p.name}" deleted`);
      if (ok !== null) loadPresets();
    };
    box.appendChild(div);
  }
}

/* ---------- config ---------- */

async function loadConfig() {
  const cfg = await api('/api/config');
  state.config = cfg;
  // Guarded field access throughout: a missing/renamed field must degrade to a
  // blank control, never throw (a throw here aborts the whole init chain and
  // leaves the UI on "connecting…" with every API healthy).
  $('station-name').textContent = cfg.stream?.station_name ?? '';
  $('music-dir').value = cfg.music_dir ?? '';
  const tmin = cfg.dj?.talk_min ?? 2, tmax = cfg.dj?.talk_max ?? 4;
  $('dj-talk-min').value = tmin;
  $('dj-talk-max').value = tmax;
  $('talk-val').textContent = talkRangeLabel(tmin, tmax);
  const smin = cfg.dj?.sent_min ?? 1, smax = cfg.dj?.sent_max ?? 3;
  $('dj-sent-min').value = smin;
  $('dj-sent-max').value = smax;
  $('sent-val').textContent = `${smin}–${smax}`;
  $('dj-style').value = cfg.dj?.style ?? '';
  // Crossfade: song-to-song lives in the Streaming card, the DJ boundary in the
  // DJ card. Both are server-side stream settings, so the values come straight
  // from the config (no client state to drift out of sync).
  const djFade = Number(cfg.dj?.crossfade_s ?? 0.5);
  const djFadeInput = $('dj-crossfade');
  if (djFadeInput) djFadeInput.value = djFade;
  const djFadeLabel = $('dj-xfade-val');
  if (djFadeLabel) djFadeLabel.textContent = (djFade === 0 ? 'off' : djFade.toFixed(1));
  const songFade = Number(cfg.stream?.crossfade_s ?? 2);
  const songFadeInput = $('crossfade-songs');
  if (songFadeInput) songFadeInput.value = songFade;
  $('dj-enabled').checked = cfg.dj?.enabled ?? true;
  $('enrich-enabled').checked = cfg.enrich?.enabled ?? true;
  $('shuffle').checked = cfg.playback?.shuffle ?? true;
  // The search term is a SERVER-side filter (playback.search narrows every
  // queue query), so it has to be restored into the box: it used to be a
  // one-way write, leaving the station playing a filtered subset while the box
  // looked empty and the library list showed everything.
  // Only repopulate an input the user is not typing in: a refresh fired by
  // another card's Save used to wipe an unsaved search / artist filter while the
  // list still showed its results.
  if (document.activeElement !== $('search')) {
    $('search').value = cfg.playback?.search ?? '';
  }
  // The chips must follow the saved selection: loadConfig runs after EVERY save
  // (DJ, volume, streaming), and replacing the sets without re-rendering left a
  // stale .on highlight that "Apply" then dropped from the config.
  const savedGenres = (cfg.playback?.genres || []).map(String);
  const savedDecades = (cfg.playback?.decades || []).map(Number);
  const chipsChanged =
    JSON.stringify([...state.activeGenres].sort()) !== JSON.stringify([...savedGenres].sort())
    || JSON.stringify([...state.activeDecades].sort((a, b) => a - b))
       !== JSON.stringify([...savedDecades].sort((a, b) => a - b));
  state.activeGenres = new Set(savedGenres);
  state.activeDecades = new Set(savedDecades);
  if (chipsChanged) {
    // allSettled: a failing chip list must not abort the rest of loadConfig.
    await Promise.allSettled([loadGenres(), loadDecades()]);
  }
  // Artist filter (playback.artists). It narrows the queue the same way the genre
  // chips do, and it is what makes the artist-run cap unsatisfiable when it names
  // a single band — the Programs card says so.
  const artistInput = $('filter-artists');
  if (artistInput && document.activeElement !== artistInput) {
    artistInput.value = (cfg.playback.artists || []).join(', ');
  }
  renderFilterNote();

  // Icecast Streaming card: port + public host (the external URL host).
  const ice = cfg.icecast || {};
  const portInput = $('icecast-port');
  if (portInput) portInput.value = ice.public_port ?? ice.port ?? 8008;
  const hostInput = $('icecast-public-host');
  if (hostInput) hostInput.value = ice.public_host || '';
  // The card must be able to turn streaming ON: without this the only way to
  // enable Icecast was the config file or .env, so the UI offered a disabled
  // card with an "Apply & restart Icecast" button that could never enable it.
  const enabledInput = $('icecast-enabled');
  if (enabledInput) enabledInput.checked = !!ice.enabled;
  const schemeInput = $('icecast-scheme');
  if (schemeInput) schemeInput.value = ice.public_scheme || '';

  await loadTtsCard();

  // Program grouping settings. The five RULES (limit, max-consecutive,
  // min-size, artist-gap, repeat-window) are owned by loadPrograms(), which
  // reads /api/programs: writing them here too meant two endpoints racing for
  // the same inputs on init, with whichever resolved last silently winning.
  $('program-enabled').checked = !!(cfg.playback?.program?.enabled ?? true);
  $('program-size').value = cfg.playback?.program?.size ?? 6;
  $('program-size-val').textContent = $('program-size').value;
  // Streaming card — listeners & dead air. These five knobs belong to that card
  // (they used to sit at the bottom of Programs); its "Apply stream settings"
  // button is the only writer, and it re-renders them from the saved config.
  $('pause-without-listeners').checked = cfg.playback?.pause_without_listeners ?? true;
  $('listener-grace').value = cfg.playback?.listener_grace_s ?? 30;
  $('silence-skip').value = cfg.playback?.silence_skip_s ?? 10;
  $('silence-db').value = cfg.playback?.silence_db ?? -50;
  $('listener-poll').value = cfg.playback?.listener_poll_s ?? 5;
  $('program-strategy-sel').value = cfg.playback?.program?.strategy ?? 'genre';

  // Volume normalization card (the running pass reports through
  // pollLoudness; only the settings are populated here so a live update
  // never clobbers what the user is typing).
  const lo = cfg.loudness || {};
  $('loudness-enabled').checked = lo.enabled ?? true;
  $('loudness-target').value = lo.target_lufs ?? -16;
  $('loudness-tp').value = lo.true_peak_ceiling ?? -1.5;
  $('loudness-boost').value = lo.max_boost_db ?? 6;
  $('loudness-min').value = lo.min_gain_db ?? -12;
  $('loudness-window').value = lo.window_seconds ?? 0;
  $('loudness-workers').value = lo.workers ?? 2;
}

// --- DJ card: speech settings are declared by the TTS service --------------
// The app owns no voice catalogue and no synthesis knobs of its own. It asks
// the service what it can do (GET /api/dj/tts) and renders exactly that: the
// voice list, each voice's languages, and one control per declared parameter
// (label, range, step, unit and help text all come from the service). Swapping
// the engine server-side changes this card with no frontend change.
state.tts = null;

function ttsParamFallback(p) {
  if (p.default !== undefined) return p.default;
  if (p.type === 'bool') return false;
  if (p.type === 'enum') {
    const first = (p.choices || [])[0];
    return first && typeof first === 'object' ? first.value : (first ?? '');
  }
  return p.min ?? 0;
}

function ttsDecimals(step) {
  const text = String(step ?? '');
  return text.includes('.') ? text.split('.')[1].length : 0;
}

function renderTtsParams(tts, values) {
  const host = $('tts-params');
  if (!host) return;
  const params = tts.params || [];
  if (!params.length) {
    host.innerHTML = '<div class="dim">This engine exposes no synthesis controls.</div>';
    return;
  }
  host.innerHTML = params.map((p) => {
    const id = `tts-param-${p.key}`;
    const label = esc(p.label || p.key);
    const help = p.help ? `<span class="dim">(${esc(p.help)})</span>` : '';
    const value = values && values[p.key] !== undefined
      ? values[p.key] : ttsParamFallback(p);
    if (p.type === 'enum') {
      const opts = (p.choices || []).map((c) => {
        const v = c && typeof c === 'object' ? c.value : c;
        const l = c && typeof c === 'object' ? (c.label || c.value) : c;
        return `<option value="${esc(v)}"${String(v) === String(value) ? ' selected' : ''}>${esc(l)}</option>`;
      }).join('');
      return `<label class="field"><span>${label} ${help}</span>`
        + `<select id="${id}" data-tts-param="${esc(p.key)}" data-tts-type="enum">${opts}</select></label>`;
    }
    if (p.type === 'bool') {
      return `<label class="field"><span><input type="checkbox" id="${id}"`
        + ` data-tts-param="${esc(p.key)}" data-tts-type="bool"${value ? ' checked' : ''} /> `
        + `${label} ${help}</span></label>`;
    }
    const step = p.step ?? (p.type === 'int' ? 1 : 0.01);
    const digits = p.type === 'int' ? 0 : ttsDecimals(step);
    const unit = p.unit ? ` ${esc(p.unit)}` : '';
    const shown = Number(value).toFixed(digits);
    // Every value here comes from the TTS service's /v1/capabilities (or a saved
    // dj.tts_params), so the numeric attributes are coerced and escaped like the
    // rest of the card: a quote in one of them broke out of the attribute.
    const num = (v, fallback) => {
      const n = Number(v);
      return Number.isFinite(n) ? n : fallback;
    };
    const min = esc(String(num(p.min, 0)));
    const max = esc(String(num(p.max, 1)));
    return `<label class="field"><span>${label}: <b id="${esc(id)}-val">${shown}</b>${unit} ${help}</span>`
      + `<input type="range" id="${esc(id)}" data-tts-param="${esc(p.key)}"`
      + ` data-tts-type="${esc(p.type || 'float')}" data-tts-digits="${digits}"`
      + ` min="${min}" max="${max}" step="${esc(String(num(step, 0.01)))}"`
      + ` value="${esc(String(num(value, 0)))}" /></label>`;
  }).join('');
  // Live numeric read-outs ("Speed: 1.05×") next to each slider.
  host.querySelectorAll('input[type=range]').forEach((el) => {
    const out = $(`${el.id}-val`);
    const digits = Number(el.dataset.ttsDigits || 0);
    const show = () => { if (out) out.textContent = Number(el.value).toFixed(digits); };
    el.oninput = show;
    show();
  });
}

function ttsParamValues() {
  const out = {};
  document.querySelectorAll('#tts-params [data-tts-param]').forEach((el) => {
    const key = el.dataset.ttsParam;
    const type = el.dataset.ttsType;
    if (type === 'bool') out[key] = el.checked;
    else if (type === 'int') out[key] = parseInt(el.value, 10);
    else if (type === 'enum') out[key] = el.value;
    else out[key] = Number(el.value);
  });
  return out;
}

function renderLanguageSelect(tts, voiceId) {
  const sel = $('dj-language');
  if (!sel) return;
  const entry = (tts.voices || []).find((v) => v.id === voiceId) || {};
  const codes = entry.languages || [];
  const names = {};
  (tts.languages || []).forEach((l) => { names[l.code] = l.name || l.code; });
  const wanted = (tts.current && tts.current.language) || codes[0] || '';
  sel.innerHTML = codes.length
    ? codes.map((c) => `<option value="${esc(c)}"${c === wanted ? ' selected' : ''}>${esc(names[c] || c)}</option>`).join('')
    : '<option value="">no languages declared</option>';
  sel.disabled = codes.length < 2;
}

function describeVoice(entry) {
  if (!entry) return '';
  const bits = [];
  if (entry.name) bits.push(entry.name);
  if (entry.gender) bits.push(entry.gender);
  if (entry.description) bits.push(entry.description);
  if (entry.note) bits.push(entry.note);
  return bits.join(' — ');
}

async function loadTtsCard() {
  let tts;
  try {
    tts = await api('/api/dj/tts');
  } catch (e) {
    $('tts-engine').textContent = '⚠ voice service unreachable';
    $('tts-status').textContent = String(e.message || e);
    $('dj-voice').innerHTML = '<option value="">—</option>';
    $('dj-language').innerHTML = '<option value="">—</option>';
    $('tts-params').innerHTML = '';
    return;
  }
  state.tts = tts;
  const eng = tts.engine || {};
  $('tts-engine').textContent = tts.ok
    ? `${eng.name || eng.id || 'engine'}${eng.version ? ' ' + eng.version : ''}`
        + (eng.runtime ? ` · ${eng.runtime}` : '')
    : '⚠ no engine — the TTS service is not ready';

  // One line about the service itself: what it is doing or what is wrong.
  const svc = tts.service || {};
  const parts = [];
  if (tts.base_url) parts.push(tts.base_url);
  if (svc.model_ready === false) parts.push(`model not loaded: ${svc.detail || svc.note || '?'}`);
  if (tts.quality && tts.quality.steps) parts.push(`${tts.quality.steps}-step quality (fixed)`);
  if (svc.renders !== undefined) parts.push(`${svc.renders} renders`);
  $('tts-status').textContent = parts.join(' · ');
  $('tts-status').className = tts.problem ? 'warn' : 'dim';
  if (tts.problem) $('tts-status').textContent = `⚠ ${tts.problem}`;

  const voices = tts.voices || [];
  const current = (tts.current && tts.current.voice) || '';
  $('dj-voice').innerHTML = voices.length
    ? voices.map((v) => {
        const langs = (v.languages || []).join('/');
        return `<option value="${esc(v.id)}"${v.id === current ? ' selected' : ''}>`
          + `${esc(v.name || v.id)}${langs ? ` · ${esc(langs)}` : ''}`
          + `${v.installed === false ? ' — not installed' : ''}</option>`;
      }).join('')
    : '<option value="">no voices offered</option>';

  const entry = voices.find((v) => v.id === $('dj-voice').value) || voices[0];
  const replaced = (tts.configured_voice && current
    && tts.configured_voice !== current)
    // textContent, so no esc(): escaped text here showed as &amp;/&quot;.
    ? ` ⚠ the configured voice “${tts.configured_voice}” is not offered by this`
      + ` engine — speaking with ${current}; press Save in this card to keep that.`
    : '';
  if (entry && entry.installed === false) {
    $('dj-voice-note').textContent =
      `⚠ ${entry.name || entry.id} is not installed yet — the DJ cannot speak `
      + 'with it. Pick one marked installed, or press “Test this voice” to install it.'
      + replaced;
    $('dj-voice-note').className = 'warn';
  } else {
    $('dj-voice-note').textContent = describeVoice(entry) + replaced;
    $('dj-voice-note').className = replaced ? 'warn' : 'dim';
  }
  renderLanguageSelect(tts, $('dj-voice').value);
  renderTtsParams(tts, (tts.current && tts.current.params) || {});
}

async function loadLLMConfig() {
  const cfg = state.config;
  if (!cfg || !cfg.llm) return;
  $('llm-enabled').checked = !!(cfg.llm.enabled ?? true);
  $('llm-url').value = cfg.llm.base_url || '';
  $('llm-timeout').value = cfg.llm.timeout_s ?? 120;
  $('llm-temperature').value = cfg.llm.temperature ?? 0.7;
  $('llm-retries').value = cfg.llm.retries ?? 2;
  // Pre-populate the dropdown with the configured model (no probe yet).
  const cur = cfg.llm.model || '';
  $('llm-model').innerHTML = cur
    ? `<option value="${esc(cur)}" selected>${esc(cur)}</option>`
    : '<option value="">— set URL and click Load models —</option>';
  await loadLLMStatus();
}

async function loadLLMStatus() {
  try {
    const h = await api('/api/health');
    const llm = h.llm || {};
    const el = $('llm-status');
    if (llm.ok) {
      el.textContent = `connected · ${llm.models?.length || 0} models`
        + (llm.model_present ? ' · configured model present' : ' · configured model MISSING');
      el.className = 'meta ' + (llm.model_present ? 'ok' : 'warn');
    } else {
      el.textContent = `not connected: ${llm.error || 'no base_url configured'}`;
      el.className = 'meta warn';
    }
  } catch (e) { /* ignore */ }
}

async function loadLLMModels() {
  const url = $('llm-url').value.trim();
  const btn = $('llm-load-models');
  btn.disabled = true; btn.textContent = 'loading…';
  try {
    const r = await api('/api/llm/models', {
      method: 'POST',
      body: JSON.stringify({ base_url: url || undefined }),
    });
    const sel = $('llm-model');
    if (r.ok && r.models && r.models.length) {
      const cur = sel.value;
      sel.innerHTML = r.models
        .map((m) => `<option value="${esc(m)}"${m === cur ? ' selected' : ''}>${esc(m)}</option>`)
        .join('');
      $('llm-status').textContent = `${r.models.length} models found`;
      $('llm-status').className = 'meta ok';
      toast(`${r.models.length} models found on the LLM server`);
    } else {
      sel.innerHTML = '<option value="">— no models / unreachable —</option>';
      $('llm-status').textContent = `no models: ${r.error || 'unknown'}`;
      $('llm-status').className = 'meta warn';
      toast(`No models found: ${r.error || 'the LLM server did not answer'}`, 'err');
    }
  } catch (e) {
    $('llm-status').textContent = `error: ${e.message}`;
    $('llm-status').className = 'meta warn';
    toast(`Loading models failed: ${e.message}`, 'err');
  } finally {
    btn.disabled = false; btn.textContent = 'Load models';
  }
}

async function testLLM() {
  const url = $('llm-url').value.trim();
  const model = $('llm-model').value;
  const btn = $('llm-test');
  const out = $('llm-test-result');
  btn.disabled = true; btn.textContent = 'testing…';
  out.textContent = 'contacting model…';
  out.className = 'meta dim';
  try {
    const r = await api('/api/llm/test', {
      method: 'POST',
      body: JSON.stringify({ base_url: url || undefined, model: model || undefined }),
    });
    if (r.ok && r.text) {
      out.textContent = `✓ ${r.model}: "${r.text.trim()}"`;
      out.className = 'meta ok';
      toast(`LLM answered — ${r.model} is reachable`);
    } else {
      out.textContent = `✗ ${r.error || 'no response'}`;
      out.className = 'meta warn';
      toast(`LLM test failed: ${r.error || 'no response'}`, 'err');
    }
  } catch (e) {
    out.textContent = `✗ ${e.message}`;
    out.className = 'meta warn';
    toast(`LLM test failed: ${e.message}`, 'err');
  } finally {
    btn.disabled = false; btn.textContent = 'Test connection';
  }
}

async function loadHealth() {
  try {
    const h = await api('/api/health');
    const bits = [
      `${h.library.total} tracks`,
      // h.llm.model is the live one: state.config is whatever GET /api/config
      // returned last, so after "Save LLM settings" the header kept naming the
      // previous model until a page reload.
      h.llm.ok ? `LLM ok (${h.llm.model || state.config?.llm?.model || ''})` : 'LLM offline',
      // Name the voice and the language that will actually speak, plus the fix:
      // "voice missing" alone sent a user hunting for a silent DJ after the
      // default voice changed.
      h.tts.ok
        ? `voice ok (${h.tts.voice || ''}${h.tts.language ? ' · ' + h.tts.language : ''})`
        : `DJ silent — ${h.tts.problem || 'voice missing'}`,
    ];
    $('health-line').innerHTML =
      `<span class="${h.llm.ok && h.tts.ok ? 'ok' : 'bad'}">${esc(bits.join(' · '))}</span>`;
  } catch (e) {
    $('health-line').textContent = 'backend unreachable';
  }
}

async function loadPrograms() {
  try {
    const p = await api('/api/programs');
    state.programData = p;
    $('program-strategy').textContent =
      `(${{ genre: 'by genre', artist: 'by artist', decade: 'by decade' }[p.strategy] || p.strategy})`;
    $('program-limit').value = p.limit;
    if (p.max_consecutive_artist !== undefined) $('program-max-consec').value = p.max_consecutive_artist;
    if (p.repeat_window !== undefined) $('repeat-window').value = p.repeat_window;
    if (p.artist_gap !== undefined) $('artist-gap').value = p.artist_gap;
    if (p.min_size !== undefined) $('program-min-size').value = p.min_size;
    const themes = p.themes || [];
    const box = $('programs');
    if (!themes.length) {
      box.innerHTML = '<div class="dim">No themes with enough tracks yet.</div>';
      renderProgramSummary();
      return;
    }
    box.innerHTML = themes.map((t) => {
      const value = t[p.strategy];
      return `<div class="program-chip${t.disabled ? ' off' : ''}"`
        + ` data-kind="${esc(p.strategy)}"`
        + ` data-value="${esc(String(value))}"`
        + ` title="${t.disabled ? 'switched off — click to play it' : 'playing — click to switch off'}">`
        + `<span class="pc-label">${esc(t.label)}</span>`
        + (t.program_size ? `<span class="pc-len">${t.program_size}</span>` : '')
        + `<span class="pc-n">${t.n}</span></div>`;
    }).join('');
    for (const chip of box.querySelectorAll('.program-chip')) {
      chip.onclick = () => {
        chip.classList.toggle('off');
        renderProgramSummary();
      };
    }
    renderProgramSummary();
  } catch (e) { /* ignore */ }
}

/* Which themes are switched OFF right now, read straight off the chips so the
 * summary and the save always agree with what the user sees. */
function disabledProgramThemes() {
  const off = [];
  for (const chip of document.querySelectorAll('#programs .program-chip.off')) {
    off.push(chip.dataset.value);
  }
  const data = state.programData;
  if (!data) return { [ 'genre' ]: [], artist: [], decade: [] };
  // Decades are numeric in the saved config; keep the round-trip stable.
  const values = data.strategy === 'decade' ? off.map(Number) : off;
  return {
    genre: data.strategy === 'genre' ? values : (data.disabled?.genre || []),
    artist: data.strategy === 'artist' ? values : (data.disabled?.artist || []),
    decade: data.strategy === 'decade' ? values : (data.disabled?.decade || []),
  };
}

/* Comma-separated artist filter -> the array the backend stores. Blank means
 * "every artist", which is the normal state. */
function parseArtistList(value) {
  return String(value || '')
    .split(',')
    .map((s) => s.trim())
    .filter(Boolean);
}

/* Artist suggestions for the queue's artist filter (biggest libraries first). */
async function loadArtistOptions() {
  const list = $('artist-options');
  if (!list) return;
  try {
    const data = await api('/api/library/artists?limit=500');
    const rows = data.artists || [];
    list.innerHTML = rows.map((a) => {
      const name = a.artist ?? a.name;
      return `<option value="${esc(String(name))}">${fmtNum(a.n)} tracks</option>`;
    }).join('');
  } catch (e) { /* suggestions are optional */ }
}

/* Temporary data: what housekeeping keeps and what the last sweep freed. */
async function loadCacheStats() {
  const el = $('cache-stats');
  if (!el) return;
  try {
    const s = await api('/api/cache');
    renderCacheStats(s);
  } catch (e) { /* leave the placeholder */ }
}

function renderCacheStats(s) {
  const el = $('cache-stats');
  if (!el || !s) return;
  if (s.enabled === false) {
    el.textContent = 'temporary data: automatic cleanup OFF';
    el.className = 'meta warn';
    return;
  }
  const mb = (n) => `${(Number(n || 0) / 1048576).toFixed(1)} MB`;
  const parts = [`temporary data: ${fmtNum(s.dj_files)} DJ breaks, ${mb(s.dj_bytes)}`];
  if (s.stale_files) parts.push(`${fmtNum(s.stale_files)} stale temp files`);
  parts.push(`keeps newest ${fmtNum(s.keep_files)}, sweeps every ${fmtNum(s.interval_minutes)} min`);
  if (s.last_run) parts.push(`last freed ${mb(s.last_removed_bytes)} at ${s.last_run.split('T')[1]}`);
  el.textContent = parts.join(' · ');
  el.className = 'meta dim';
}

/* ONE function owns the Genres/decades card's note (it used to be artist-only;
 * two writers on one element means the last render wins and the card lies). */
function renderFilterNote() {
  renderDecadeNote();
}

function renderProgramSummary() {
  const data = state.programData;
  const el = $('programs-summary');
  if (!data || !el) return;
  const chips = document.querySelectorAll('#programs .program-chip');
  const off = document.querySelectorAll('#programs .program-chip.off').length;
  const on = chips.length - off;
  const offTracks = [...document.querySelectorAll('#programs .program-chip.off')]
    .reduce((n, c) => n + Number(c.querySelector('.pc-n')?.textContent || 0), 0);
  const reachable = Math.max(0, (data.candidate_tracks || 0) - offTracks);
  const lib = Number(data.library_tracks) || 0;
  const parts = [];
  if (!on) {
    // Not silence: the rotation is empty, so the queue falls back to a flat
    // shuffle — still excluding everything switched off, including the themes
    // that sit outside the top-N list.
    parts.push('⚠ no theme selected — programs stop and the queue falls back to a '
      + 'flat shuffle of the remaining tracks');
  } else {
    parts.push(`${on} of ${chips.length} themes on`);
    if (lib) parts.push(`${fmtNum(reachable)} of ${fmtNum(lib)} tracks reachable (${Math.round(100 * reachable / lib)}%)`);
  }
  if (data.eligible > chips.length) {
    parts.push(`${data.eligible - chips.length} smaller themes outside the top ${data.limit}`);
  }
  if (off) parts.push(`${off} switched off — they stay out of the queue in every mode`);
  const cap = Number(data.max_consecutive_artist) || 2;
  if (data.cap_enforceable === false) {
    // Don't state a rule the queue is going to break: with too few artists to
    // rotate through (an explicit single-artist selection, say) the builder
    // relaxes the cap rather than going silent.
    parts.push(`artist limit relaxed — the current selection has too few artists `
      + `to keep ${cap} in a row apart`);
  } else {
    parts.push(cap > 1
      ? `max ${cap} songs in a row by the same artist`
      : 'never two songs in a row by the same artist');
  }
  const gap = Number(data.artist_gap) || 0;
  if (gap > 1) {
    if (data.gap_enforceable === false) {
      parts.push(`artist spacing relaxed — ${fmtNum(gap)} tracks apart needs at `
        + `least ${fmtNum(gap)} artists in the selection`);
    } else {
      parts.push(`same artist no closer than ${fmtNum(gap)} tracks`);
    }
  }
  const breaks = Number(data.gap_breaks) || 0;
  if (breaks > 0) {
    // The queue builder is best-effort here: it says how often it had to give
    // way in the queue that is waiting right now, instead of pretending.
    parts.push(`spacing gave way ${fmtNum(breaks)}× in the current queue`);
  }
  const win = Number(data.repeat_window);
  if (win > 0) parts.push(`no repeat within ${fmtNum(win)} songs`);
  el.textContent = parts.join(' · ');
  el.className = 'meta ' + (on ? 'dim' : 'warn');
}

async function loadLibraryStats() {
  try {
    const s = await api('/api/library');
    const stats = s.library;
    const sources = stats.meta_sources || {};
    const sourceBits = Object.entries(sources)
      .map(([k, v]) => `${v} from ${k}`).join(', ');
    let html = `playable <b>${stats.playable}</b> / ${stats.total} total`;
    if (stats.excluded)
      html += ` · <span class="warn">${stats.excluded} skipped</span>`;
    if (sourceBits) html += `<br><span class="dim">guessed: ${esc(sourceBits)}</span>`;
    if (stats.excluded && stats.unknown_reasons) {
      const reasons = Object.entries(stats.unknown_reasons || {})
        .map(([k, v]) => `${esc(stats.reason_labels?.[k] || k)}: ${v}`)
        .join(', ');
      if (reasons)
        html += `<br><span class="warn">unknown: ${reasons}</span>`;
    }
    $('library-stats').innerHTML = html;
  } catch (e) { /* ignore */ }
}

async function pollScan() {
  let s;
  try {
    s = await api('/api/library/scan');
  } catch (e) {
    scanPoll = null;  // let the next press start a fresh chain
    return;
  }
  const el = $('scan-status');
  if (s.running) {
    el.textContent = `scanning… ${s.total_seen} files seen, ${s.added} new`;
    el.className = 'meta dim';
    scanPoll = setTimeout(pollScan, 1500);
    return;
  }
  scanPoll = null;
  if (s.error) {
    el.textContent = `⚠ ${s.error}`;
    el.className = 'meta warn';
    loadHealth();
  } else {
    const skipped = Number(s.skipped_names) || 0;
    el.textContent = s.finished_at
      ? `last scan: +${s.added} new, ${s.updated} updated`
      : 'idle';
    if (skipped) {
      // Files whose names are not valid UTF-8 cannot be stored in the index;
      // say so here instead of letting them look like they were scanned.
      el.textContent += ` · ${fmtNum(skipped)} file(s) skipped (names are not `
        + 'valid UTF-8 — rename and rescan)';
      el.className = 'meta warn';
    } else {
      el.className = 'meta dim';
    }
    // Guarded: pollScan is invoked bare from a timer, so an unguarded reject
    // here became an unhandled rejection and the rest of the refresh never ran
    // (a busy DB during a scan is exactly when /api/library/decades can 500).
    for (const p of [loadGenres(), loadDecades(), loadHealth(), loadLibraryStats(),
                     loadLoudness()]) {
      Promise.resolve(p).catch((e) => console.warn('refresh after scan failed:', e));
    }
  }
}

/* ---------- volume normalization ---------- */

function renderLoudness(s) {
  const el = $('loudness-status');
  if (!el || !s) return;
  const total = Number(s.library_total) || 0;
  const measured = Number(s.library_measured) || 0;
  const pending = Number(s.queue) || 0;
  const ungraded = Math.max(0, measured - (Number(s.library_graded) || 0));

  // The bar is LIBRARY progress (measured / playable), not progress of the
  // current run: a run's counters reset whenever the app restarts, which used
  // to leave the bar stuck at 0% while thousands of tracks were still pending.
  const pct = total ? Math.min(100, Math.round((measured / total) * 100)) : 0;
  $('loudness-bar').style.width = `${pct}%`;

  const parts = [];
  if (s.running) {
    parts.push(`measuring… ${fmtNum(measured)} of ${fmtNum(total)} tracks done (${pct}%)`);
    if (pending) {
      parts.push(`${fmtNum(pending)} left${s.eta_seconds ? ` · ~${fmtEta(s.eta_seconds)} remaining` : ''}`);
    } else {
      parts.push('finishing the last file');
    }
  } else if (pending) {
    parts.push(`${fmtNum(measured)} of ${fmtNum(total)} measured (${pct}%)`);
    parts.push(`${fmtNum(pending)} never measured — press “Measure missing”`);
  } else if (total) {
    parts.push(`all ${fmtNum(total)} tracks measured`);
  } else {
    parts.push('no tracks in the library yet — run a library scan first');
  }
  if (ungraded) parts.push(`${fmtNum(ungraded)} unmeasurable (they play at their own level)`);
  if (s.missing) parts.push(`${fmtNum(s.missing)} gone from disk (a rescan cleans those up)`);
  if (!s.enabled) parts.push('normalization is OFF — songs play at their own level');
  if (s.error) parts.push(`⚠ ${s.error}`);
  el.textContent = parts.join(' · ');
  el.className = 'meta ' + (s.error ? 'warn' : 'dim');
  $('loudness-current').textContent = s.current ? `last analyzed: ${s.current}` : '';

  // Button affordances: the count makes "Measure missing" obviously different
  // from "Re-analyze all", and a no-op click is impossible.
  const analyze = $('loudness-analyze');
  analyze.textContent = pending ? `Measure missing (${fmtNum(pending)})` : 'Measure missing';
  analyze.disabled = pending === 0;
  analyze.title = pending
    ? `${pending} tracks have no measurement yet (new files, or never reached)`
    : 'nothing pending — every track has a measurement';
  $('loudness-stop').disabled = !s.running;
  $('loudness-reset').disabled = measured === 0;
}

async function loadLoudness() {
  try {
    renderLoudness(await api('/api/loudness/status'));
  } catch (e) { /* ignore */ }
}

async function pollLoudness() {
  let s = null;
  try {
    s = await api('/api/loudness/status');
  } catch (e) {
    loudnessPoll = null;  // a failed poll ends the chain; a button restarts it
    return;
  }
  renderLoudness(s);
  // Keep polling while a pass runs (2 s) and while a backlog exists (5 s), so
  // the numbers stay truthful after a scan adds files while nothing is running.
  const pending = Number(s.queue) || 0;
  if (s.running) loudnessPoll = setTimeout(pollLoudness, 2000);
  else if (pending) loudnessPoll = setTimeout(pollLoudness, 5000);
  else loudnessPoll = null;
}

// Start the poller unless one is already running. Every loudness button and the
// init path call THIS, not pollLoudness(): the chain is self-recursive, and
// calling it directly added one more concurrent loop per press.
// The handle is claimed SYNCHRONOUSLY: the old `if (!x) poll()` guard saw null
// while the first chain was still awaiting its fetch, so two quick clicks ran
// two concurrent chains and each overwrote the other's handle (the survivor
// could then never be cancelled).
function startLoudnessPoll() {
  if (loudnessPoll) return;
  loudnessPoll = true;   // placeholder until the first reply schedules a timer
  pollLoudness();
}

function startScanPoll() {
  if (scanPoll) return;
  scanPoll = true;
  pollScan();
}

/* ---------- wiring ---------- */

function wire() {
  $('listen').onclick = toggleListen;
  $('volume').oninput = (e) => { if (audio) audio.volume = e.target.value / 100; };
  // stream-link is filled in by renderState() from live state (Icecast-aware).
  const link = $('stream-link');
  link.href = `${location.origin}/stream.mp3`;
  $('icecast-copy').onclick = () => {
    const u = $('icecast-url');
    if (u && u.value && u.value !== '(icecast disabled)') {
      // navigator.clipboard only exists on a secure origin, and this radio is
      // normally served over plain http on the LAN — claiming "Copied!" there was
      // a lie (the optional call silently did nothing).
      if (!navigator.clipboard) {
        toast('The clipboard needs https — select the URL and copy it by hand', 'err');
        return;
      }
      navigator.clipboard.writeText(u.value).then(() => {
        $('icecast-copy').textContent = 'Copied!';
        setTimeout(() => { $('icecast-copy').textContent = 'Copy'; }, 1500);
        toast('Stream URL copied to the clipboard');
      }).catch(() => {
        toast('Could not reach the clipboard — select the URL and copy it by hand', 'err');
      });
    } else {
      toast('Icecast is disabled, so there is no external stream URL yet', 'info');
    }
  };

  // Streaming card: apply the Icecast settings AND the listeners/dead-air knobs
  // (which live here now), restarting Icecast only when the configuration that
  // binds it actually changed. The port drives both the internal listen port and
  // the external (published) port in the single-container deployment; changing it
  // requires the Docker port mapping to match too (see .env ICECAST_PORT). The
  // public host just changes the displayed URL.
  $('icecast-apply').onclick = async () => {
    const statusEl = $('icecast-apply-status');
    const port = parseInt($('icecast-port').value, 10);
    const host = ($('icecast-public-host').value || '').trim();
    if (!port || port < 1 || port > 65535) {
      statusEl.textContent = 'invalid port';
      statusEl.className = 'meta warn';
      toast('Icecast port must be between 1 and 65535 — nothing was saved', 'err');
      return;
    }
    statusEl.textContent = 'saving…';
    statusEl.className = 'meta dim';
    try {
      const before = await api('/api/config');
      const patch = {
        icecast: {
          enabled: $('icecast-enabled') ? $('icecast-enabled').checked : true,
          port, public_port: port, public_host: host,
          public_scheme: $('icecast-scheme') ? $('icecast-scheme').value : '', 
        },
        stream: {
          // Crossfade between two songs: how much of the outgoing tail overlaps
          // the incoming head. 0 = hard cut.
          crossfade_s: Math.min(12, Math.max(0, numOr('crossfade-songs', 2))),
        },
        playback: {
          // Presence: stop the station while nobody is listening, and start it
          // again when somebody connects.
          pause_without_listeners: $('pause-without-listeners').checked,
          listener_grace_s: Math.min(3600, Math.max(0, numOr('listener-grace', 30))),
          listener_poll_s: Math.min(300, Math.max(1, numOr('listener-poll', 5))),
          // Dead air: a track that goes silent (an album's hidden gap, a silent
          // tail, a file that decodes to nothing) is skipped instead of left on
          // the air. 0 keeps it playing.
          silence_skip_s: Math.min(600, Math.max(0, numOr('silence-skip', 10))),
          silence_db: Math.min(-1, Math.max(-100, numOr('silence-db', -50))),
        },
      };
      const saved = await api('/api/config', {
        method: 'PUT', body: JSON.stringify(patch),
      });
      // Restart Icecast only if a restart-affecting value changed (port), or
      // if it was just enabled. public_host alone needs no restart.
      const beforePort = before.icecast?.port ?? before.icecast?.public_port;
      const afterPort = saved.icecast?.port ?? saved.icecast?.public_port;
      const beforeEnabled = !!before.icecast?.enabled;
      const afterEnabled = !!saved.icecast?.enabled;
      if (afterPort !== beforePort || (afterEnabled && !beforeEnabled)) {
        statusEl.textContent = 'restarting Icecast…';
        await api('/api/icecast/restart', { method: 'POST' });
        statusEl.textContent = 'restarted ✓';
        toast(`Stream settings saved — Icecast restarted on port ${afterPort}`);
      } else {
        statusEl.textContent = 'saved ✓';
        toast('Stream settings saved');
      }
      statusEl.className = 'meta dim';
      loadIcecastStatus();
      await refreshConfig();
    } catch (e) {
      statusEl.textContent = `error: ${e.message}`;
      statusEl.className = 'meta warn';
      toast(`Saving stream settings failed: ${e.message}`, 'err');
    }
  };

  $('skip').onclick = () => act('Skip', () => api('/api/transport/skip', { method: 'POST' }),
    'Skipped to the next track');
  $('pauseresume').onclick = async () => {
    // The action comes from the last state we saw, not from the button label:
    // the label only follows WebSocket frames, so with the socket down a click
    // re-sent the same action forever and the station never resumed.
    const paused = !!state.paused;
    const ok = await act(paused ? 'Resume' : 'Pause',
      () => api(`/api/transport/${paused ? 'resume' : 'pause'}`, { method: 'POST' }),
      paused ? 'Playback resumed' : 'Playback paused');
    if (ok !== null) state.paused = !paused;
  };
  $('preview').onclick = async () => {
    $('preview').disabled = true;
    $('preview').textContent = '🎙 generating…';
    try {
      const r = await api('/api/dj/preview', { method: 'POST', body: '{}' });
      $('np-dj').textContent = r.text;
      if (r.audio_url) {
        const el = $('preview-audio');
        el.hidden = false; el.src = r.audio_url;
        // .catch like the test-voice button: an autoplay refusal here used to
        // surface as an unhandled rejection while the toast claimed success.
        el.play().catch(() => toast('Press play on the preview player', 'info'));
        toast('DJ line generated — playing the preview');
      } else {
        toast('The DJ line was written but the voice service returned no audio '
              + '— check the TTS status line in DJ settings', 'err');
      }
    } catch (e) {
      toast(`Preview failed: ${e.message}`, 'err');
    }
    $('preview').disabled = false;
    $('preview').textContent = '🎙 Preview DJ line';
  };

  $('save-dir').onclick = async () => {
    const dir = $('music-dir').value.trim();
    if (!dir) {
      // An empty music_dir resolves to the app's own working directory, so the
      // next Rescan walked the app folder and flagged the whole library missing.
      toast('Enter the music folder first — nothing was saved', 'err');
      return;
    }
    const ok = await act('Save directory', () => api('/api/config', {
      method: 'PUT', body: JSON.stringify({ music_dir: dir }),
    }), 'Music folder saved');
    if (ok !== null) refreshConfig();
  };
  $('llm-load-models').onclick = () => loadLLMModels();
  $('llm-test').onclick = () => testLLM();
  // `x || fallback` swallows a legitimate 0 (temperature 0 = deterministic) and
  // `Number('')` is 0, so an emptied retries field silently saved "no retries".
  const numOr = (id, fallback) => {
    const s = $(id).value.trim();
    return s === '' ? fallback : Number(s);
  };
  $('save-llm').onclick = async () => {
    // Editing the URL empties the model dropdown ("click Load models"). Sending
    // that empty value wiped llm.model, and the DJ silently fell back to its
    // templated line forever. Same guard the voice select has.
    const modelChoice = $('llm-model').value;
    const patch = {
      llm: {
        enabled: $('llm-enabled').checked,
        base_url: $('llm-url').value.trim(),
        ...(modelChoice ? { model: modelChoice } : {}),
        timeout_s: numOr('llm-timeout', 120),
        temperature: numOr('llm-temperature', 0.7),
        retries: numOr('llm-retries', 2),
      },
    };
    // Through act(): a rejected save (422 on an unknown key, a dead server) used
    // to throw out of the handler and leave the card looking saved.
    const ok = await act('Save LLM settings',
      () => api('/api/config', { method: 'PUT', body: JSON.stringify(patch) }),
      'LLM settings saved');
    if (ok === null) return;
    await loadLLMStatus();
    loadHealth();
  };
  $('llm-url').onchange = () => { $('llm-model').innerHTML = '<option value="">— click Load models —</option>'; };
  $('scan').onclick = async () => {
    const ok = await act('Library scan', () => api('/api/library/scan', {
      method: 'POST',
      body: JSON.stringify({ music_dir: $('music-dir').value.trim() }),
    }), 'Library scan started — progress shows in the Library card');
    if (ok !== null) startScanPoll();
  };
  $('scan-full').onclick = async () => {
    // A full scan re-identifies every file (web/AI lookups included) and is the
    // only way to confirm that many files really are gone: a normal rescan
    // refuses to delete when most of the library disappeared at once, because
    // that usually means a stale mount rather than a tidy-up.
    if (!confirm('Full rescan: re-identify every file (slower, uses the web/AI '
                 + 'lookups again) AND remove rows for files that are really '
                 + 'gone — including their play history.\n\nUse this only if '
                 + 'the files were genuinely deleted. Continue?')) return;
    const ok = await act('Full scan', () => api('/api/library/scan', {
      method: 'POST',
      body: JSON.stringify({ music_dir: $('music-dir').value.trim(), full: true }),
    }), 'Full rescan started — this one re-identifies every file');
    if (ok !== null) startScanPoll();
  };
  $('cache-clean').onclick = async () => {
    const btn = $('cache-clean');
    btn.disabled = true; btn.textContent = 'cleaning…';
    try {
      const r = await api('/api/cache/clean', { method: 'POST' });
      renderCacheStats(r.stats);
      const files = Number(r.report?.removed_files) || 0;
      const freed = Number(r.report?.removed_bytes) || 0;
      toast(files > 0
        ? `Cache cleaned — ${files} file${files === 1 ? '' : 's'}, `
          + `${(freed / 1048576).toFixed(1)} MB freed`
        : 'Cache cleaned — nothing to remove');
    } catch (e) {
      $('cache-stats').textContent = `cleanup failed: ${e.message}`;
      $('cache-stats').className = 'meta warn';
      toast(`Cache clean failed: ${e.message}`, 'err');
    } finally {
      btn.disabled = false; btn.textContent = 'Clean now';
    }
  };
  if ($('filter-artists')) $('filter-artists').oninput = renderFilterNote;
  $('do-search').onclick = () => loadTracks($('search').value.trim());
  $('search').onkeydown = (e) => { if (e.key === 'Enter') $('do-search').click(); };

  // Both buttons disable while in flight AND take the selection before
  // awaiting: a double-click used to send the same list twice (two replaces,
  // two skips — the second skip advanced past the first track the user picked).
  $('queue-selected').onclick = async () => {
    if (!state.selected.size) { toast('Select some tracks first', 'info'); return; }
    const ids = [...state.selected];
    const n = ids.length;
    state.selected.clear();
    $('queue-selected').disabled = true;
    const ok = await act('Add to queue', () => api('/api/queue', {
      method: 'POST',
      body: JSON.stringify({ track_ids: ids }),
    }), `${n} track${n === 1 ? '' : 's'} added to the queue`);
    $('queue-selected').disabled = false;
    if (ok === null) return;
    loadTracks($('search').value.trim()); loadQueue();
  };
  $('play-selected').onclick = async () => {
    if (!state.selected.size) { toast('Select some tracks first', 'info'); return; }
    const ids = [...state.selected];
    const n = ids.length;
    state.selected.clear();
    $('play-selected').disabled = true;
    const ok = await act('Play selection', async () => {
      await api('/api/queue', {
        method: 'POST',
        body: JSON.stringify({ track_ids: ids, replace: true }),
      });
      return api('/api/transport/skip', { method: 'POST' });
    }, `Queue replaced with your ${n} selected track${n === 1 ? '' : 's'}`);
    $('play-selected').disabled = false;
    if (ok === null) return;
    loadTracks($('search').value.trim()); loadQueue();
  };
  $('clear-queue').onclick = async () => {
    const ok = await act('Clear the queue', () => api('/api/queue/clear', { method: 'POST' }),
      'Queue cleared — the DJ will refill it');
    if (ok !== null) loadQueue();
  };

  $('apply-filters').onclick = async () => {
    // One action, one line of feedback: the queue rebuild is part of applying
    // the filters, not a second thing the user asked for.
    const ok = await act('Apply filters', async () => {
      await api('/api/config', {
        method: 'PUT',
        body: JSON.stringify({
          playback: {
            genres: [...state.activeGenres],
            // Same contract as the genres: an empty list means "every decade".
            decades: [...state.activeDecades].sort((a, b) => a - b),
            shuffle: $('shuffle').checked,
            search: $('search').value.trim(),
            artists: parseArtistList($('filter-artists') ? $('filter-artists').value : ''),
          },
        }),
      });
      return api('/api/queue/clear', { method: 'POST' });
    }, 'Filters applied — the queue was rebuilt');
    if (ok === null) return;
    loadTracks($('search').value.trim()); loadQueue(); loadDecades();
  };

  // Choosing a voice: ask the TTS service to install it if it is not there yet,
  // verify that it now reports the voice as available, then refresh the card
  // (languages and controls can differ per voice/engine). Activation is still a
  // UI-only change — "Save DJ settings" persists it, like any other setting.
  $('dj-voice').onchange = async () => {
    const keep = ttsParamValues();
    const voiceId = $('dj-voice').value;
    const note = $('dj-voice-note');
    const known = (state.tts && state.tts.voices) || [];
    const entry = known.find((v) => v.id === voiceId);
    renderLanguageSelect(state.tts || {}, voiceId);
    if (entry && entry.installed === false) {
      note.textContent = '⏳ asking the voice service to install it…';
      note.className = 'dim';
      try {
        const r = await api('/api/dj/voices/install', {
          method: 'POST',
          body: JSON.stringify({ voice: voiceId }),
        });
        const ok = (r.installed || []).includes(voiceId)
                   && (r.available || []).includes(voiceId);
        if (!ok) {
          note.textContent = `✗ install failed: ${(r.failed || []).join(', ') || 'unknown reason'}`;
          note.className = 'warn';
          toast(`Voice ${voiceId} could not be installed: `
                + `${(r.failed || []).join(', ') || 'unknown reason'}`, 'err');
          return;
        }
        note.textContent = '✓ installed & verified';
        toast(`Voice ${voiceId} installed — press Save DJ settings to use it`);
      } catch (e) {
        note.textContent = `✗ ${e.message}`;
        note.className = 'warn';
        toast(`Voice ${voiceId} install failed: ${e.message}`, 'err');
        return;
      }
    }
    await loadTtsCard();
    $('dj-voice').value = voiceId;
    renderLanguageSelect(state.tts || {}, voiceId);
    // Keep whatever the user had already dialled in on the sliders.
    renderTtsParams(state.tts || {},
                    { ...(((state.tts || {}).current || {}).params), ...keep });
  };

  $('test-voice').onclick = async () => {
    const voice = $('dj-voice').value;
    const language = $('dj-language').value;
    const btn = $('test-voice');
    btn.disabled = true;
    btn.textContent = '⏳ synthesizing…';
    try {
      // The sample text matches the language being tested, so what you hear is
      // the language the DJ will actually speak.
      const text = language === 'ru'
        ? 'В эфире Виртуальный DJ. Сейчас прозвучит трек, который вы давно ждали.'
        : "Hey listeners, this is your Virtual DJ — let's keep the vibes flowing through the night.";
      const r = await api('/api/dj/preview', {
        method: 'POST',
        body: JSON.stringify({ text, voice, language, params: ttsParamValues() }),
      });
      if (r && r.audio_url) {
        const a = $('preview-audio');
        a.hidden = false;
        a.src = r.audio_url;
        a.play().catch(() => {});
        toast(`Voice ${voice} speaks ${language === 'ru' ? 'Russian' : 'English'} `
              + '— sample playing');
      } else {
        toast('The voice service returned no audio — check the TTS status line '
              + 'in this card', 'err');
      }
    } catch (e) {
      toast(`Voice test failed: ${e.message}`, 'err');
    } finally {
      btn.disabled = false;
      btn.textContent = '▶ Test this voice';
    }
  };
  $('save-program').onclick = async () => {
    // Without a loaded theme list there is nothing to read the switched-off
    // set from, and disabledProgramThemes() would silently send [] — the user's
    // whole exclusion set re-enabled by a click on a card that failed to load.
    if (!state.programData) {
      toast('The program themes are not loaded yet — nothing saved', 'err');
      return;
    }
    const ok = await act('Save programs', () => api('/api/config', {
      method: 'PUT',
      body: JSON.stringify({
        playback: {
          program: {
            enabled: $('program-enabled').checked,
            size: Number($('program-size').value),
            strategy: $('program-strategy-sel').value,
            limit: Math.max(1, Number($('program-limit').value) || 20),
            max_consecutive_artist:
              Math.min(10, Math.max(1, Number($('program-max-consec').value) || 2)),
            min_size:
              Math.min(10, Math.max(1, Number($('program-min-size').value) || 2)),
            // Stored as the exclusion set, so a theme that shows up later (a
            // new genre after a scan) starts ON.
            disabled: disabledProgramThemes(),
          },
          // The repeat window applies in every mode (programs or flat), so it
          // sits beside the program block rather than inside it.
          repeat_window:
            Math.min(1000, Math.max(0, Number($('repeat-window').value) || 0)),
          // "The same artist shall not repeat for at least N tracks." Applies in
          // programs and in the flat shuffle, and spans refills.
          artist_gap:
            Math.min(500, Math.max(0, Number($('artist-gap').value) || 0)),
          // NOTE: the listeners/dead-air knobs (pause_without_listeners,
          // listener_grace_s, listener_poll_s, silence_skip_s, silence_db) are
          // NOT here any more — they belong to the Streaming card and are saved
          // by its "Apply stream settings" button. Writing them from this card
          // too would let a "Save programs" click silently revert what the
          // user just set in Streaming.
        },
      }),
    }), 'Program settings saved');
    if (ok !== null) await loadPrograms();
  };
  $('program-select-all').onclick = () => {
    for (const chip of document.querySelectorAll('#programs .program-chip')) {
      chip.classList.remove('off');
    }
    renderProgramSummary();
    toast('Every theme switched back on — press Save programs to apply', 'info');
  };
  $('program-size').oninput = (e) =>
    ($('program-size-val').textContent = e.target.value);
  $('save-dj').onclick = async () => {
    let tmin = Number($('dj-talk-min').value), tmax = Number($('dj-talk-max').value);
    if (tmax < tmin) [tmin, tmax] = [tmax, tmin];
    let smin = Number($('dj-sent-min').value), smax = Number($('dj-sent-max').value);
    if (smax < smin) [smin, smax] = [smax, smin];
    // Everything about speech comes from the card that was rendered from the
    // engine's own declaration: the voice, the language and one value per
    // declared parameter — stored verbatim, so a new engine's parameters persist
    // without a code change. They are only sent when the card HAS a voice: with
    // the TTS service down the select renders empty, and saving that empty value
    // would wipe dj.voice and silence the station even after the service returns.
    const voiceSel = $('dj-voice');
    const hasVoice = !!(voiceSel && voiceSel.value);
    const patch = {
      dj: {
        enabled: $('dj-enabled').checked,
        talk_min: tmin,
        talk_max: tmax,
        sent_min: smin,
        sent_max: smax,
        style: $('dj-style').value.trim(),
        // How the DJ's breaks meet the music (0 = the DJ waits for silence).
        crossfade_s: Math.min(12, Math.max(0, numOr('dj-crossfade', 0.5))),
        ...(hasVoice ? {
          voice: voiceSel.value,
          language: $('dj-language').value,
          tts_params: ttsParamValues(),
        } : {}),
      },
      enrich: { enabled: $('enrich-enabled').checked },
    };
    const spokeFor = hasVoice
      ? ` — voice ${voiceSel.value}, language ${$('dj-language').value}`
      : ' (voice kept: the TTS service is not answering)';
    const ok = await act('Save DJ settings', () => api('/api/config', {
      method: 'PUT',
      body: JSON.stringify(patch),
    }), `DJ settings saved${spokeFor}`);
    if (ok !== null) refreshConfig();
  };
  const refreshTalkLabel = () => {
    const tmin = Number($('dj-talk-min').value), tmax = Number($('dj-talk-max').value);
    $('talk-val').textContent = talkRangeLabel(tmin, tmax);
  };
  const refreshSentLabel = () => {
    const smin = Number($('dj-sent-min').value), smax = Number($('dj-sent-max').value);
    $('sent-val').textContent = `${Math.min(smin, smax)}–${Math.max(smin, smax)}`;
  };
  $('dj-talk-min').oninput = refreshTalkLabel;
  $('dj-talk-max').oninput = refreshTalkLabel;
  $('dj-sent-min').oninput = refreshSentLabel;
  $('dj-sent-max').oninput = refreshSentLabel;
  // Label follows the slider the way the talk/sentence labels do, so the number
  // being saved is visible before the button is pressed.
  const refreshDjXfade = () => {
    const v = Number($('dj-crossfade').value);
    $('dj-xfade-val').textContent = v === 0 ? 'off' : v.toFixed(1);
  };
  $('dj-crossfade').oninput = refreshDjXfade;
  // (Synthesis controls carry their own listeners: see renderTtsParams.)
  $('save-preset').onclick = async () => {
    const name = $('preset-name').value.trim();
    if (!name) { toast('Give the preset a name first', 'info'); return; }
    const ok = await act('Save preset', () => api('/api/presets', { method: 'POST', body: JSON.stringify({ name }) }),
      `Preset “${name}” saved`);
    if (ok === null) return;
    $('preset-name').value = ''; loadPresets();
  };

  // (The #test-voice handler is assigned next to the voice picker above, where
  // it can pick a Russian or English sample from the selected voice's profile. A
  // second assignment used to sit here and overwrote it with an English-only
  // sample, so testing a Russian voice spoke English.)

  // Volume normalization card.
  $('save-loudness').onclick = async () => {
    const num = (id, fallback) => {
      // `Number('')` is 0 and 0 is finite, so an emptied field used to save 0
      // instead of the documented default (clearing "Peak ceiling" wrote 0 dBTP).
      const s = $(id).value.trim();
      if (s === '') return fallback;
      const v = Number(s);
      return Number.isFinite(v) ? v : fallback;
    };
    // ONE PUT: this handler used to fire the identical request twice (once
    // unguarded, once through act()), so every save wrote the config twice and a
    // failure in the first could never be reported.
    const ok = await act('Save volume settings', () => api('/api/config', {
      method: 'PUT',
      body: JSON.stringify({
        loudness: {
          enabled: $('loudness-enabled').checked,
          target_lufs: num('loudness-target', -16),
          true_peak_ceiling: num('loudness-tp', -1.5),
          max_boost_db: num('loudness-boost', 6),
          min_gain_db: num('loudness-min', -12),
          window_seconds: Math.round(num('loudness-window', 0)),
          workers: Math.round(num('loudness-workers', 2)),
        },
      }),
    }), 'Volume settings saved');
    if (ok === null) return;
    await refreshConfig();
    startLoudnessPoll();
  };
  $('loudness-analyze').onclick = async () => {
    const ok = await act('Start measuring', () => api('/api/loudness/analyze', { method: 'POST', body: '{}' }),
      'Measuring missing tracks — progress shows below');
    if (ok !== null) startLoudnessPoll();
  };
  $('loudness-stop').onclick = async () => {
    const ok = await act('Stop measuring', () => api('/api/loudness/stop', { method: 'POST', body: '{}' }),
      'Measuring paused — resumes where it stopped');
    if (ok !== null) startLoudnessPoll();
  };
  $('loudness-reset').onclick = async () => {
    const st = await api('/api/loudness/status').catch(() => null);
    const n = st ? Number(st.library_measured) || 0 : 0;
    // Spell out the difference from "Measure missing": this one DISCARDS the
    // measurements the library already has and redoes all of them.
    if (!confirm(`Discard all ${n} measurements and measure the whole library `
                 + 'again?\n\nOnly needed after changing the analyzed window, or '
                 + 'to refresh stale results. New/unmeasured tracks are covered by '
                 + '"Measure missing" instead. Playback continues normally while '
                 + 'this runs.')) return;
    const ok = await act('Reset measurements', () => api('/api/loudness/reset', { method: 'POST', body: '{}' }),
      `All ${n} measurements discarded — re-measuring the library`);
    if (ok !== null) startLoudnessPoll();
  };
}

async function init() {
  wire();
  // Everything below is inside the safety net, INCLUDING loadConfig: it used to
  // run before `safe` existed, so any throw in it aborted the whole init chain
  // (no loaders, no WebSocket, no pollers) and left the UI on "connecting…"
  // while every API was healthy.
  const safe = (p) => Promise.resolve(p).catch((e) => console.warn('loader failed:', e));
  await safe(loadConfig());
  // Run the data loaders concurrently, but don't let one failing loader
  // abort the rest (and thereby the WebSocket + live status).
  await Promise.all([
    // Start from the SAVED search term, not an empty one: the queue follows
    // playback.search, so the list must show the same subset the station plays.
    safe(loadGenres()), safe(loadDecades()), safe(loadTracks(savedSearch())),
    safe(loadQueue()), safe(loadPresets()), safe(loadHistory()),
    safe(loadHealth()), safe(loadPrograms()), safe(loadLLMConfig()),
    safe(loadLoudness()), safe(loadCacheStats()), safe(loadArtistOptions()),
  ]);
  startScanPoll();
  startLoudnessPoll();
  connectWS();
  loadIcecastStatus();
  setInterval(() => safe(loadHistory()), 30000);
  setInterval(() => safe(loadHealth()), 30000);
  setInterval(() => safe(loadIcecastStatus()), 5000);
}

init().catch((e) => console.error('init failed:', e));
