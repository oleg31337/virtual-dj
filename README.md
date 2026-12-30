# Virtual DJ

An always-on internet radio station for your own MP3 collection, with an AI DJ
that actually talks about the music.

It scans your library, builds a continuous MP3 stream, and every few tracks a
synthesized DJ voice introduces the next song with real facts about it — pulled
from your file tags and enriched from MusicBrainz/Wikipedia, then written by a
local LLM and spoken by a local neural voice. Nothing leaves your network except
optional metadata lookups.

Point VLC, Winamp, Sonos, or any browser at the stream URL and it just plays.

```
┌──────────┐   scan    ┌──────────┐  facts   ┌─────────┐  script  ┌────────────┐
│ /mnt/mp3 │ ────────► │  SQLite  │ ───────► │ Ollama  │ ───────► │ TTS service│
└──────────┘  mutagen  │ library  │ MusicBr. │  (LLM)  │          │ Supertonic │
                       └────┬─────┘          └─────────┘          └─────┬──────┘
                            │ next track                   DJ voice   │ HTTP
                            ▼                                         ▼
                       ┌──────────────────────────────────────────────────┐
                       │  Broadcaster — ffmpeg → frame-aligned MP3 stream │
                       └───────────────────────┬──────────────────────────┘
                                               │  /stream.mp3
                     ┌─────────────────────────┼─────────────────────────┐
                     ▼                         ▼                         ▼
                   VLC                      Sonos                    Browser
```

The voice lives in its own container behind a small HTTP API
(`GET /v1/capabilities`, `POST /v1/speech`), so the station never embeds a
speech engine: it asks the service which voices, languages and knobs exist and
renders the DJ card from that answer. Swapping engines is a service-side change —
see [`docs/tts-service.md`](docs/tts-service.md).

## Features

- **Real radio stream** — one continuous `/stream.mp3` any player can open. New
  listeners join mid-song and start hearing audio instantly.
- **Stops when nobody listens** — with no listener connected (browser, Icecast or
  both) the station pauses itself — no decoding, no track consumed, no DJ break
  written — and starts again the moment somebody tunes in. While paused it keeps
  sending silence, so the Icecast mount never disappears and a new player can
  always dial in.
- **Talking DJ** — an LLM writes a short intro from the track's actual metadata;
  the TTS service speaks it. Frequency, length, persona, voice, language and the
  engine's own knobs are all tunable.
- **Grounded facts** — tags first, then MusicBrainz/Wikipedia. The prompt is
  fact-constrained to keep the DJ from making things up.
- **Self-repairing metadata** — when a file has no usable tags, the scanner
  guesses artist/title from the filename and folder, then **confirms the guess
  on the web** (MusicBrainz + iTunes, fully cached). Anything still unnamed is
  registered by its file name with `Unknown` as the artist — **no file is ever
  kept out of playlists for having bad tags**.
- **Broad format support** — MP3, FLAC, OGG/Opus, M4A/MP4, WAV and **WMA**
  (ASF tags included) are all scanned, tagged and streamed.
- **Non-Latin? Kept.** Cyrillic, Greek, Japanese and other scripts are valid
  track names — the scanner keeps them, recovers a romanised form when the
  tags are corrupt (using the local LLM), and lets the DJ announce them.
- **Every track gets a genre.** Web lookups provide a genre when they can; for
  the rest, the local LLM is the guaranteed second opinion. No playable track
  is left with an unknown genre, so themed playlists work for the whole library.
- **Themed programs.** The queue is grouped into DJ-style "programs" — runs of
  tracks sharing a genre, an artist, or a decade — with the DJ announcing each
  vibe switch before the next block. The *Programs* card lists the themes
  (biggest by track count first) and every one can be switched off with a click:
  switched-off themes never reach the queue, in any strategy.
- **Playlist rules that hold.** No band plays more than 2 songs in a row, no
  artist comes back within 10 tracks, no song repeats within 50 plays, and every
  program's length scales with how much its theme actually holds — so a small
  genre gets a short run instead of being skipped. All of them are enforced
  across programs, refills and the flat shuffle, shown in the *Programs* card
  (including when the current selection makes one unenforceable), and tunable
  one by one. See [Playlist rules](#playlist-rules).
- **Genre and decade selection.** The *Genres/decades* card's chips are a
  selection: with nothing picked everything plays, and once you pick genres
  and/or decades only those are queued — in programs, in the flat shuffle and in
  the library browser alike. A selection on the same dimension as the program
  theme also narrows the *rotation*; a cross-dimension selection is ANDed into
  every program's tracks.
- **Artist filter.** The *Genres/decades* card's artist field narrows the queue
  to the artists you list (comma-separated, suggestions from your library, blank
  = every artist). It composes with the genre/decade chips and the search box.
- **Even volume across the whole library.** Every track is measured once
  (EBU R128 loudness + true peak) and then streamed at its own fixed gain, so
  loud songs are pulled down and quiet ones lifted — without the level being
  ridden inside a song. The measurement pass runs in the background at low
  priority, is resumable, and can be watched and tuned in the *Volume
  normalization* card (see [Volume normalization](#volume-normalization)).
- **Web control panel** — live now-playing with the DJ's script, library
  browser/search, the *Genres/decades* selection, queue editing and reordering,
  DJ voice settings with a "test this voice" preview,
  the *Programs* card (themes, rules, program length), presets, the loudness
  card with per-track gains, DJ/voice settings, the *Streaming* card (Icecast
  on/off, port and public host, plus the listener-presence and dead-air rules:
  stop when nobody is listening, how long to wait, how often to check, and when
  a silent stretch is skipped) and a running report of temporary data with a
  **Clean now** button. Every save/apply reports what it did in a short line in
  the corner of the page — so a click never looks like it did nothing. Includes
  a browser player.
- **Your library, untouched** — the scanner only ever reads your music files.

## Requirements

- Linux, Python 3.11+
- `ffmpeg` and `ffprobe` on PATH (`sudo apt install ffmpeg`)
- [Ollama](https://ollama.com) reachable on your network, for DJ scripts
  (optional — the station plays music fine without it; the DJ just stays
  silent until an Ollama endpoint is configured)
- a TTS service container (part of `docker-compose.yml`; Supertonic 3 by
  default) — internet access on its first run to fetch the model (~400 MB into
  its own volume)

## Install

```bash
git clone <your-repo-url> virtual-dj
cd virtual-dj
./run.sh                      # creates .venv, installs deps, downloads the
                              # default voices, starts on :8420
```

`run.sh` is the canonical launcher. It:

1. creates a Python venv (`.venv`) if missing and installs `requirements.txt`;
2. asks the TTS service to make the configured voice usable (best-effort — no
   service reachable yet means the app still starts, and the DJ card can install
   a voice later);
3. launches the server on `0.0.0.0:8420` (override with `--host`/`--port`).

To run the server directly instead: `python -m app.main --host 0.0.0.0 --port 8420`.

> The speech service is its own process. `docker compose up -d tts` brings it up
> on `http://127.0.0.1:9000`; without it the station keeps playing music and the
> DJ stays quiet (the health line and the DJ card both say why). Voices can be
> installed any time from the DJ card, or with `python -m app.voices --list` /
> `python -m app.voices M2`.

Then open **http://localhost:8420**, set your music folder in the Library
panel (or pre-seed it, see below), and hit **Rescan**.

### Pre-seeding the config

Copy the example and edit it before first run:

```bash
cp config.example.json data/config.json   # then edit music_dir / llm / etc.
```

All keys are optional — anything omitted falls back to the defaults in
`app/config.py`. The web UI writes this same `data/config.json` file, so you
rarely need to edit it by hand.

### The DJ voice

Speech is **not** part of the station: a separate container (`tts` in
`docker-compose.yml`) runs the engine behind a small HTTP API and holds the
models in its own volume. The app asks it what it can do and renders the DJ card
from the answer, so nothing about voices is hardcoded here any more.

- **Engine: Supertonic 3** (`TTS_ENGINE=supertonic3`), ONNX on CPU. Ten styles —
  `M1`–`M5` and `F1`–`F5` — all of which speak English *and* Russian.
- **Quality is fixed at 5 diffusion steps** (`TTS_STEPS=5`), deliberately not a
  UI knob: at 2 steps the model garbles words (measured 54–77 % Russian WER
  against 9–36 % at 5).
- **The DJ card** shows every voice the service offers with an *installed*
  marker, plus a language switch (**English / Russian**) for the chosen voice,
  plus one control per parameter the engine declares — today *speaking speed*
  and *pause after each sentence*, both fixed server-side ranges. Whatever you
  set is stored under `dj.tts_params` and sent with every line.
- **Installing** a voice is one click in the card (`POST /v1/voices/{id}/install`)
  or `python -m app.voices M2`; `--list` prints what the service advertises.
- **A different engine** (voice cloning, a cloud API, anything) is a
  service-side change: implement the adapter, and the card re-renders itself
  from the new `/v1/capabilities`. `piper` is still shipped as a second engine
  (`TTS_ENGINE=piper`) as a working example of that.

The wire contract, engine adapter interface and deployment details are in
[`docs/tts-service.md`](docs/tts-service.md); `scripts/e2e_tts.sh` re-verifies the
whole path (capabilities → app card → preview audio) against a live stack.

### How the DJ's text is prepared

The engine reads what it is given, so the *text* decides whether the delivery
sounds like a host or like a catalogue entry. Three things are now enforced:

- **Spelled-out dates and numbers.** The prompt asks the LLM for
  "nineteen ninety-nine", never "1999", and the app spells any bare year that
  still slips through (`1984` -> `nineteen eighty-four`) before synthesis.
  Russian is treated the same way for a different reason: the neural voice
  invents numbers when it has to read digits (measured: "в 1989 году" came back
  as 979 / 1089 / 1977 in different takes), so years and counts are written out
  with the right grammatical case — "в тысяча девятьсот восемьдесят девятом
  году", "сто двадцать ударов в минуту" (`app/ru_numbers.py`).
- **Names in their spoken form.** Stylised spellings are written the way they are
  said — P!nk is "Pink", Ke$ha is "Kesha", Panic! at the Disco is "Panic at the
  Disco", deadmau5 is "dead mouse" — and symbols that are not pronounced are
  dropped. The LLM is told to say them plainly but never to invent a different
  name.
- **Punctuation for breath.** Short clauses; a comma is a small pause, an em dash
  a longer one. Measured: the engine's own punctuation pauses only reach
  0.10–0.26 s, which is why the `sentence_pause` parameter (below) adds a real
  sentence gap on top.

The same preparation runs on anything you type into **Test this voice**, so the
preview shows (and speaks) the line as it will go on air rather than the raw
input. The code guarantees the date spelling and the stress marks; the *name*
rewriting is the LLM's job, so it depends on the model you point Hermes at
following the instruction — check it once with your own Ollama.

#### Russian stress marks: only one character worked

The Russian voice guesses stress, and guesses wrong on homographs
(*за́мок* the castle vs *замо́к* the lock). An espeak-based engine (the `piper`
adapter) obeys exactly one mark:

| Written | Result |
|---|---|
| `´` **directly after** the stressed vowel (combining acute, U+0301) | correct stress ✅ |
| `´` as a plain acute (U+00B4) — *what the prompt used to ask for* | **silently ignored** ❌ |
| `ʼ` / `ʹ` (modifier letter/prime) | **read aloud as the character's name** 💥 |
| mark written *before* the vowel | ignored ❌ |

So the LLM is asked for a plain `´` after the vowel (easy to produce) and the app
rewrites whatever it gets into that character, moving it to the far side of the
vowel and dropping marks with no vowel to attach to. Ё is always written as `ё`,
never `е`.

Whether that mark is *kept* is the engine's call, not the app's: the service
declares `text.stress_marks` in `/v1/capabilities`, and an engine without the
concept (Supertonic 3) gets the marks stripped instead of pronouncing the glyph.

**The chosen voice sets the DJ's language.** Every Supertonic style speaks both
languages, so the card carries an explicit **English / Russian** switch
(`dj.language`); the app clamps it to what the selected voice actually declares.
Picking Russian makes intros written in Russian and spoken natively, with no
transliteration; picking English transliterates Cyrillic names so an English
voice can say them. There is no per-song language detection: the whole station
speaks the language you select in the DJ card.

## Playlist rules

Five knobs shape the queue, and they are enforced in every mode — themed
programs, the flat shuffle, across refills and across restarts:

| Knob (`playback.*`) | Default | Rule |
|---|---|---|
| `program.max_consecutive_artist` | `2` | No more than 2 songs in a row by one band (`1` = never back-to-back) |
| `artist_gap` | `10` | The same artist may not come back within 10 tracks (`0` = off) |
| `repeat_window` | `50` | A song may not repeat within 50 plays (`0` = off) |
| `program.size` | `6` | The longest program — taken by the biggest theme |
| `program.min_size` | `2` | The shortest program — for the smallest theme |

Three more say *what* the queue is built from: `genres`, `decades` and `artists`
(the *Genres/decades* card), `program.limit` (how many themes take part) and the
per-theme on/off switches in the *Programs* card. All of them live in
`data/config.json` and are editable from the web UI.

### How they interact

- **Programs are contiguous runs of one theme**, and the DJ announces every
  switch — including the first program of a refill, which used to slip through
  unannounced.
- **The artist gap beats the no-long-runs cap.** With a 10-track gap, two songs
  by one band in a row cannot happen at all: the stricter rule wins.
- **A theme that cannot fill its program is skipped** for that round and another
  program is used — "not enough songs for this genre/band, move on". The builder
  tries strict spacing first, then relaxed spacing, then themes that are
  themselves inside the gap, so a small rotation never goes silent.
- **Same dimension narrows, cross dimension ANDs.** Picking the 90s while
  theming programs by decade restricts the rotation to 1990s programs; picking
  the 90s while theming by genre filters each program's tracks instead.
- **Spacing needs artists to space.** The gap needs at least as many distinct
  artists in the selection as the gap itself; with fewer (a single-band filter, a
  one-artist genre) the builder plays the longest-absent artist and the card
  reports **artist spacing relaxed**, plus how often it gave way.
- **The card never claims a rule the queue will break.** `cap_enforceable` and
  `gap_enforceable` come from the same functions the builder uses, so switching
  to a single artist makes the summary say "artist limit relaxed" instead of
  stating a rule that cannot hold.
- **The station never goes silent.** If no theme can fill a program the queue
  falls back to a *filtered* flat shuffle (your selection still applies). Only a
  filter that matches nothing at all falls back to the whole library.

### Measured on the reference library (10,158 tracks)

| What | Result |
|---|---|
| Artist gap, live queue | 63 songs, **0 violations**, closest an artist came back was exactly 10, longest run 1 |
| Artist gap, 10-configuration matrix | held in genre, decade and flat modes; held across program boundaries in artist mode; 18–19 of 20 themes aired per 120 songs, every program exactly its theme's length |
| No long runs | longest run dropped from 6 songs to 2; 19/20 genre themes, 20/20 artist themes, 8/8 decade themes still fill a program |
| Program scaling | Rock (2,840 tracks) runs 6, Electronic (1,093) runs 3, the rest of the rotation runs 2 — live queue `Rock:6 … Jazz:2 · Trip Hop:2` |
| Repeat window | over 600 songs the closest a song came back was 64 plays (211 with a 200-song window) |
| Decade selection | chips 2000s 3,381 · 1990s 2,391 · 1980s 699 · 1970s 387 · 1960s 157 · 1950s 29 · 1940s 3 · 1930s 2 · 1920s 3, plus 2,527 tracks with no usable year; selecting 80s+90s gave a queue with 0 tracks outside them ("covers 3,090 tracks") |


## Playback stops when nobody is listening

A LAN radio spends most of its life with no audience. With
`playback.pause_without_listeners` on (the default), the station **stops itself**
once nobody is connected — no MP3 decoding, no track consumed, no DJ break
written and spoken by the LLM — and **starts again the moment somebody tunes in**.

Presence is counted from two independent places, because the two kinds of
listener are visible in different ways:

| Listening via | Counted by | Reaction |
|---|---|---|
| Browser player or `mpv`/`curl` on `/stream.mp3` | the broadcaster, exactly | within half a second |
| Winamp / VLC / Sonos on the Icecast mount | Icecast's status page, polled every `playback.listener_poll_s` (5 s) | within one poll |

The app's own Icecast relay also reads `/stream.mp3` (it is marked `?internal=1`):
it is served like any other client but never counts as an audience — otherwise
presence could never reach zero and the station would never stop.

Three knobs (*Streaming* card in the web UI — "Listeners & dead air" — or
`playback.*` in `config.json`, or the `VDJ_PAUSE_WITHOUT_LISTENERS` /
`VDJ_LISTENER_GRACE_S` / `VDJ_LISTENER_POLL_S` environment variables). The card's
**Apply stream settings** button is the one control that writes them, next to the
dead-air rules below; the Programs card no longer carries them:

| Setting | Default | Meaning |
|---|---|---|
| `pause_without_listeners` | `true` | The whole feature. Off = play to an empty room, as before. |
| `listener_grace_s` | `30` | How long to keep playing after the last listener leaves, so a player that reconnects is not a stop. `0` = stop immediately. |
| `listener_poll_s` | `5` | How often Icecast is asked how many listeners the mount has. |

**There is always a stream on the mount.** The app relays `/stream.mp3` into
Icecast, and Icecast disconnects a source that sends nothing for
`<source-timeout>` (30 s in the bundled `icecast.xml`). A dropped source takes
the mount with it: every connected player is cut off, and one that dials in
while the mount is gone gets nothing at all — players do not recover from that
on their own, you have to stop and start them. A keep-alive thread therefore
broadcasts silence whenever nothing else is playing, so the source never goes
idle. That covers the pause, and the stalls that are not pauses: the backoff
after a run of unplayable files (measured on a real system: the mount was being
dropped about 30 s after the library went missing, over and over), and the gap
while an encoder starts up. A paused station therefore stays on air, and a
player that dials in hears music again within a poll. The queue is not touched
while paused: the next track starts where it left off.

**An Icecast that cannot be asked is not an empty room.** If Icecast is enabled
but its status page does not answer, presence is *unknown*, the music keeps
playing, and the Playback card says so. A monitoring outage must never take the
station off air.

**Resume beats the empty house.** Pressing **Resume** in the web page keeps the
station playing even though nobody is listening: the owner's explicit Play
outranks the CPU saving, and the rule re-arms by itself as soon as somebody has
actually listened and left again. Without that, a Resume over an empty house was
undone `listener_grace_s` later — music for 30 seconds and then silence, which
looks exactly like a broken button (the *Listen* button "fixed" it only because
connecting a player makes you a listener). The presence line says when the rule
is on hold this way.

## Crossfades

Two overlaps, two places, because they are different musical decisions:

| Setting | Card | Default | Meaning |
|---|---|---|---|
| `stream.crossfade_s` | Streaming → *Crossfade between songs* | `2.0` | Seconds of overlap between one song and the next (equal-power, so there is no dip in level) |
| `dj.crossfade_s` | DJ settings → *Crossfade with the music* | `0.5` | Seconds of overlap at a DJ boundary: the song runs into the first words, and the last words into the next song |

Both are `0…12` seconds; `0` is a hard cut, which is what the station did before
these existed. A boundary that involves a DJ break uses `dj.crossfade_s`
whichever side it is on.

How it works: the outgoing item is stopped `fade` seconds before its end, and the
incoming item's encoder takes two inputs — that unplayed tail and the new file —
mixes them with `acrossfade`, then carries on with the rest of the new file in
the same process. So there is no second encoder, no gap, and the listeners'
buffers never notice.

**The length has to be measured, not read.** The fade is placed from the file's
real length (`ffprobe -count_packets`, one background pass while the item plays),
never from the catalogue's header estimate: a VBR MP3 without a Xing header
reports a length that can be off by a minute, and cutting a song there would
truncate real music. An item whose length is not known yet simply plays to its
end and the next one starts with a plain cut — the overlap is an improvement, not
a precondition. If the mix cannot be built at all (a moved file, a corrupt
tail), the item is played plainly and the log says so; silence is never served in
its place.

## Listening

External players (Winamp / VLC / Sonos) consume the **Icecast mount**, which the
app relays into a managed Icecast2 server running in the same process/container:

| Player  | How |
|---------|-----|
| Winamp  | File → Play URL → `http://<host>:8008/virtualdj` |
| VLC     | Media → Open Network Stream → `http://<host>:8008/virtualdj` |
| Sonos   | Add a radio station by URL in the S2 app → same URL |
| Browser | Just open `http://<host>:8420` and hit **Listen** (uses `/stream.mp3`) |
| CLI     | `mpv http://<host>:8420/stream.mp3` |

Port `8008` is the default Icecast port (change `ICECAST_PORT` in `.env`), and
`virtualdj` is the default mount (change `ICECAST_MOUNT`). The browser player
uses the app's own `/stream.mp3`; only external players need the Icecast mount.

In the browser the page feeds that stream to the audio element through **Media
Source Extensions** (`fetch` + `SourceBuffer`), and only falls back to a plain
`<audio src="/stream.mp3">` where MP3 in MSE is unavailable. That is not
decoration: Chrome/Edge 159+ (Edge 159.0.4402.72+, Chrome 161 — upstream
regression, crbug 599011115) will not start an *open-ended* MP3 in a media
element until ~1 MiB has arrived, which is 45-60 s of silence at 128 kbps on a
live stream, with the play button stuck on "Listen". The MSE path starts in
about a second in every browser.

The **Streaming** card in the web UI carries a *Stream through Icecast* checkbox:
it writes `icecast.enabled` and **Apply stream settings** brings the relay up (or
down) without touching `.env`; the same button saves the listener-presence and
dead-air knobs that sit under it. The port field sets both the listen port and the
published port — in the bundled container the listen port must stay `8008`, so
change the host-side mapping with `ICECAST_PORT` in `.env` instead.

## Exposing the station to the internet

The station is built to be listened to from outside the LAN, and that changes
what has to be protected. Two surfaces exist, and they have different rules:

| Surface | What it is | Protection |
|---|---|---|
| **Audio** — the Icecast mount (`:8008/<mount>`) and `/stream.mp3` | the radio | none by design (that is the point) |
| **Control** — the web UI, `/api/*`, `/ws` | rewrites the config, rescans, spends LLM/TTS work, reads the library | `VDJ_AUTH_PASSWORD` |

Set the password before you open the port:

```bash
# .env
VDJ_AUTH_PASSWORD=<something long>
VDJ_AUTH_USER=admin          # optional
```

With it set, everything except `/stream.mp3` and `/api/health` answers `401` until
the browser has been given the credentials once (HTTP Basic — the browser caches
them and sends them on every request, including `<audio>` and the WebSocket, so
the UI keeps working). Scripts can use `Authorization: Bearer <password>`.
Repeated wrong attempts are rate-limited per address (20/min, then `429`).
Leaving it unset keeps the old LAN-only behaviour: no password, no change.

Other protections that apply whether or not a password is set:

- **Icecast passwords are generated, not defaulted.** `icecast.source_password`
  and `icecast.admin_password` used to be `hackme`/`admin` — published
  credentials, on a port that is usually exposed. If nothing is configured, the
  app now mints a random password on first boot and keeps it in
  `data/config.json`, so the relay, the rendered `icecast.xml` and the metadata
  client always agree (a container rebuild does not change it). Set
  `ICECAST_SOURCE_PASSWORD` / `ICECAST_ADMIN_PASSWORD` in `.env` to choose your
  own. `GET /api/config` shows them as `***`.
- **Listener ceilings.** `stream.max_listeners` (default 100) caps simultaneous
  `/stream.mp3` connections; `icecast.max_listeners` (default 100) is rendered
  into the mount. `0` disables the ceiling.
- **`?internal=1` is loopback-only.** That flag marks the app's own relay so it
  does not count as an audience; a remote client passing it would be invisible to
  the presence watcher, so it is ignored off-loopback.
- **Request ceilings:** 1000 rows per list endpoint, 2000 queued items, 500
  tracks per enqueue, 2000 characters per speech preview.
- **No server-side request forgery.** The LLM card probes a URL on the server;
  only `http(s)` targets are accepted, credentials-in-URL and link-local /
  metadata addresses (`169.254.169.254`) are refused.
- **Library scans are confined.** A scan target must exist, be a directory, and
  not be a system path (`/`, `/proc`, `/etc`, …) — a scan removes rows for files
  no longer under its root, so a stray `/` used to rescope the whole library.
- **Security headers** on every response (`nosniff`, `X-Frame-Options: DENY`,
  `Referrer-Policy: no-referrer`, `Permissions-Policy`), plus a strict CSP on the
  HTML (`script-src 'self'`).

Reverse-proxy notes: terminate TLS in front of the app and pass it through
unchanged; publish only the port you actually need (a listener-only setup needs
the Icecast port, not `8420`); and if Icecast is reachable from the internet,
block `/admin/*` at the proxy — Icecast's admin interface lives on the same
socket as the mount and can retitle or kill the source.

## If the music library is not mounted

The app watches playback, not just the database: a queued file that cannot be
opened is flagged (`missing = 1`, so it is never queued again) and the station
stops rather than spinning.

If the music share is unmounted (or moved), you get a clear warning in the
**Now playing** card — *"N queued files in a row could not be played … is the
music library mounted?"* — and the app backs off progressively (up to 30 s
between attempts) instead of burning through the queue. Remount the share, then
run a **library scan** to restore the affected tracks (the scan clears the flag
for files that are back and removes the rows for files that are gone).

**A scan will not delete a library that suddenly vanished.** Rows for files that
are gone are removed on a rescan, but two guards stop a *broken walk* from being
mistaken for a tidy-up: a scan that sees **0 files** under the root removes
nothing, and so does a scan that would remove **25+ files and more than half**
of the indexed tracks under that root — both report *"nothing was removed"* in
the Library panel. That is the failure mode worth guarding: a stale NFS mount
can return some directories and hide others, and deleting those rows would also
throw away their play history (which the repeat window and artist spacing rely
on). When files really were deleted, **Full rescan** in the Library panel is the
way to say so — it re-identifies every file and performs the removals.

Without those guards an unmounted share is pathological: every miss returns
instantly, so the queue is consumed at ~700 items/second and re-filled forever —
and because each refill stamps new DJ talks, the DJ LLM gets called continuously
(measured: ~34,000 queue items and 13 LLM calls a minute, indefinitely).

## Running with Docker

The app ships a `Dockerfile` and a `docker-compose.yml` with **two** services:
`virtual-dj` (the station) and `tts` (the speech engine behind an HTTP API).
Everything the app writes — `config.json`, the SQLite library DB and the DJ
cache — lives in a **named volume** mounted at `/data`, so it survives container
restarts and upgrades; the speech models live in a **separate `tts-models`
volume** owned by the `tts` service. Your music library is mounted **read-only**
from the host (the DJ never writes to it).

```bash
cp .env.example .env        # edit at least MUSIC_DIR to point at your music
docker compose up -d --build
```

Then open **http://localhost:8420**.

On first start the `tts` service **downloads and loads the model** into its own
volume (Supertonic 3, ~400 MB), then installs the configured voice; the station
waits for neither — it starts, plays music, and shows *"TTS service … not ready"*
in the health line until the voice is up.
It also **auto-scans `/music` on first boot** (the container's `music_dir`
defaults to `/music`, which is where your host library is mounted), so the
station indexes your music with no setup. If `/music` is empty or unmounted,
the Library panel shows a clear "No audio files found" / "Music folder not
found" message instead of failing silently. To rescan after adding files, use
the **Rescan** button in the Library panel (or change the path there).

### What the container does for you

- **Runs as root on purpose**: Icecast2 must start as root so its `<changeowner>`
  can drop to `nobody` — MP3 source mounts only serve when that privilege drop
  happens. The single image owns Icecast end-to-end (renders `icecast.xml` from
  `data/config.json`, supervises the daemon, relays the stream into it), so the
  read-only-rootfs / cap-drop hardening of the old split stack does not apply.
- **Healthcheck** against `/api/health`; the container reports `healthy` once
  the app is serving, and `restart: unless-stopped` keeps it up.
- Application code is read-only; all mutable state lives under `/data` (the
  named volume) and `/tmp` (icecast logs / runtime files).
- Music is mounted read-only at `/music` (override with the `music_dir` config
  in the web UI if you want a different in-container path).

### Reaching an Ollama on the host

If Ollama runs on the Docker host, point the container at it with
`VDJ_OLLAMA_URL=http://host-gateway:11434` in `.env` (or your host's LAN IP).

### Upgrading

```bash
docker compose pull   # or: docker compose up -d --build
```

Your `data` volume is untouched — config, library DB and the DJ cache carry
over — and so is `tts-models`, so the engine is not re-downloaded.

> **If the DJ goes silent after an upgrade**, check the voice first: the health
> line and the DJ card both name the reason (`docker logs virtual-dj | grep -i
> "DJ breaks are OFF"`, or `curl -s localhost:9000/v1/health`). The usual causes
> are a `tts` container that is still downloading its model, or a configured
> voice the engine no longer offers (the default changed, or you switched
> `TTS_ENGINE`). The station keeps playing music either way. Fix it by picking a
> voice marked *installed* in the DJ card, or install the configured one with
> `docker exec virtual-dj python -m app.voices --list` / `python -m app.voices M2`.

## Configuration

Three layers, in increasing precedence:

| Layer | Holds | Notes |
|---|---|---|
| `.env` | docker compose inputs: host ports, the host music path, Icecast credentials, worker counts | only read by `docker-compose.yml`; it maps them into the container's environment |
| container env (`VDJ_*`) | first-boot defaults the app reads directly | set by compose, or `docker run -e ...`; a value already saved in `config.json` wins over both |
| `data/config.json` | everything the web UI writes — the app's live settings | created on first run, never committed, survives restarts and upgrades |

So: change a host port or a mount in `.env`, change *behaviour* in the web UI (or
`config.json`). An **empty** value always means "unset": the bundled compose
forwards `"${VAR:-}"`, and a blank string neither clobbers a default nor crashes
the app (a blank numeric value used to raise `int("")` at import).

### `.env` (docker compose)

| Key | Default | Meaning |
|-----|---------|---------|
| `HTTP_PORT` | `8420` | Host port published for the UI + stream |
| `MUSIC_DIR` | `/mnt/mp3` | **Host** path to your music (mounted `:ro` at `/music`) |
| `VDJ_LOG_LEVEL` | `info` | Log verbosity (`debug`, `info`, `warning`, `error`); an unrecognised value logs a warning and falls back to `info` instead of failing the boot |
| `VDJ_NO_VOICE_DOWNLOAD` | `0` | `1` = skip the first-run voice download |
| `VDJ_ICECAST_ENABLED` | `1` | `0` disables Icecast delivery (the browser player still works) |
| `ICECAST_PORT` | `8008` | Icecast listen **and** published host port (both sides of the mapping — change together) |
| `ICECAST_MOUNT` | `virtualdj` | Mountpoint external players open (`http://<host>:<port>/<mount>`) |
| `ICECAST_SOURCE_PASSWORD` | `hackme` | Relay password the app's pusher uses to connect to Icecast |
| `ICECAST_PUBLIC_HOST` | _blank_ | Host shown in the web UI's stream URL (blank = derive from the browser) |
| `ICECAST_ADMIN_PASSWORD` | `admin` | Icecast admin/status password (loopback-only) |
| `ICECAST_RELAY_PASSWORD` | = source password | Icecast relay password (loopback-only) |
| `VDJ_ICECAST_HOSTNAME` | `virtual-dj` | Hostname Icecast reports in its status page (cosmetic) |
| `VDJ_MUSIC_DIR` | `/music` | Music folder **inside** the container (change with the volume mapping) |
| `VDJ_LOUDNESS_WORKERS` | `2` | Parallel loudness analyses (one ffmpeg each) |
| `VDJ_OLLAMA_URL` | _unset_ | Ollama endpoint (e.g. `http://host-gateway:11434` for host Ollama) |
| `VDJ_OLLAMA_MODEL` | _unset_ | Model used for DJ scripts |

### In-container environment overrides

Useful for `docker run` / a non-compose install; the web UI writes to
`config.json` instead:

| Variable | Default | Meaning |
|----------|---------|---------|
| `VDJ_DATA_DIR` | `./data` | Where state is kept (config, DB, voices, logs, cache) |
| `VDJ_DB_PATH` | `$VDJ_DATA_DIR/vdj.sqlite3` | Library database file |
| `VDJ_MUSIC_DIR` | `~/Music` | Initial music folder (the container image sets `/music`) |
| `VDJ_OLLAMA_URL` | `http://127.0.0.1:11434` | Ollama endpoint |
| `VDJ_OLLAMA_MODEL` | `qwen3.5:9b` | Model used for DJ scripts |
| `VDJ_HOST` / `VDJ_PORT` | `0.0.0.0` / `8420` | Bind address and port |
| `VDJ_LOG_LEVEL` | `info` | Console log verbosity |
| `VDJ_NO_VOICE_DOWNLOAD` | `0` | `1` = skip the first-run voice download |
| `VDJ_LOUDNESS_WORKERS` | `2` | Parallel loudness analyses |
| `VDJ_ICECAST_*` | see above | The Icecast settings compose forwards |

### `data/config.json`

The sections the web UI does not already document elsewhere in this file:

| Key | Default | Meaning |
|---|---|---|
| `music_dir` | `~/Music` (`/music` in the container) | Where the library lives |
| `playback.shuffle` | `true` | Flat shuffle when programs are off |
| `playback.genres` / `playback.decades` / `playback.artists` | `[]` | The *Genres/decades* card's selection: empty = everything |
| `playback.search` | `""` | Free-text filter applied to every queue fill |
| `playback.program.*` | see [Playlist rules](#playlist-rules) | Theming, program length, artist rules |
| `playback.program.disabled.{genre,artist,decade}` | `[]` | Themes switched off in the *Programs* card (a stored exclusion list, so a new genre starts ON) |
| `dj.enabled` | `true` | Speak between tracks at all |
| `dj.voice` | `M2` | The voice id the TTS service advertises — the station's pick is Supertonic's `M2`, the most natural Russian of the ten styles, and it speaks English too. The card lists whatever the service offers, with installed state |
| `dj.language` | `ru` | What the DJ speaks: `en` or `ru`, clamped to the languages the chosen voice declares. Script language and synthesis language at once |
| `dj.tts_params.{speed,sentence_pause}` | `1.0` / `0.3` | The engine's own knobs, exactly as the service declares them in `/v1/capabilities` — the card renders one control per declared parameter and stores your values here. Out-of-range values are clamped server-side and the response says so |
| `dj.style` | _warm radio host_ | The LLM persona |
| `dj.talk_min` / `dj.talk_max` | `2` / `4` | Tracks between DJ breaks (randomized) |
| `dj.sent_min` / `dj.sent_max` | `1` / `3` | Sentences per DJ line |
| `dj.gain_db` | `0.0` | Trim applied to the voice only |
| `dj.prefetch_depth` | `3` | DJ lines rendered ahead of playback |
| `tts.base_url` | `http://127.0.0.1:9000` (`http://tts:9000` in compose) | Where the speech service lives. Nothing else about the engine is configured here |
| `llm.enabled` / `llm.base_url` / `llm.model` | `true` / `127.0.0.1:11434` / `qwen3.5:9b` | The Ollama endpoint used for scripts |
| `llm.temperature` / `llm.retries` / `llm.timeout_s` | `0.7` / `2` / `120` | Sampling and resilience |
| `stream.bitrate_kbps` | `128` | MP3 bitrate of the broadcast |
| `stream.sample_rate` / `stream.channels` | `44100` / `2` | Encoder output format |
| `stream.station_name` | `Virtual DJ` | Shown by players and in Icecast |
| `icecast.enabled` | `false` | Stream through the bundled Icecast as well (the *Streaming* card) |
| `icecast.port` / `icecast.mount` / `icecast.public_host` | `8008` / `virtualdj` / _blank_ | Listen port, mountpoint, advertised host |
| `icecast.source_password` / `hostname` / `host` | `hackme` / `virtual-dj` / `127.0.0.1` | Credentials and identity |
| `enrich.enabled` | `true` | MusicBrainz/Wikipedia lookups for DJ facts |
| `enrich.timeout_s` / `enrich.user_agent` | `15` / `VirtualDJ/1.0 …` | Lookup politeness settings |
| `websearch.enabled` / `websearch.timeout_s` | `true` / `12` | Fallback web lookups for missing metadata |
| `ai.free_text_genre` | `true` | Let the local LLM fill genres web lookups miss |

`cache.*`, `logging.*` and `loudness.*` each have their own table below.


### Temporary data (cleaned up automatically)

The app renders a DJ line to an mp3 the first time it says it and caches it. That
cache, plus TTS scratch space and any partially written download, is **pruned
automatically** — you never have to clean it by hand:

| Knob (`data/config.json` → `cache`) | Default | Meaning |
|------------------------------------|---------|---------|
| `enabled` | `true` | Run the periodic sweep at all |
| `cleanup_interval_minutes` | `10` | How often the sweep runs |
| `dj_keep_files` | `100` | Keep at least this many recent breaks |
| `dj_max_age_hours` | `48` | Delete breaks older than this |
| `dj_max_mb` | `256` | Overall size budget for the break cache (`0` = no limit) |
| `tmp_grace_minutes` | `60` | Age before a partial `*.tmp`/`*.part` file is considered abandoned |

A sweep runs on startup and then on the interval. A break the queue is about to
play is never removed, and **voice models are never touched** (they are
downloads, not cache). The **Library** card shows the current footprint —
*"temporary data: N DJ breaks, X MB · keeps newest 100, sweeps every 10 min"* —
with a **Clean now** button that sweeps immediately.

### Log file

Besides the console (`docker logs`), the app writes a bounded rotating log to
`data/logs/virtual-dj.log` (`logging.to_file`, `logging.max_mb` = 5,
`logging.backups` = 3). That file is what to read when an incident needs
diagnosing without attaching to the container.

### Strict config writes

`PUT /api/config` rejects any key the app does not read with **HTTP 422** and
lists it (`{"unknown": ["playback.repeat_windows"]}`). A mistyped key used to be
stored and silently ignored — the UI showed the setting as saved while nothing
consumed it. The same gate runs when a **preset is applied** (`POST
/api/presets/{name}/apply`), and the URL/host checks travel with it: a saved
preset cannot smuggle a `file://` LLM endpoint or an Icecast host the API itself
refuses. Both responses return the config **redacted** (`***` for the Icecast
passwords), as `GET /api/config` always did.

### What the control surface refuses to do

Guards that exist because the API port is reachable from wherever it is exposed:

- `music_dir` must be a real directory **outside** the system trees (`/etc`,
  `/proc`, `/root`, `/usr/…`, the home directory itself) — matched by containment,
  not by an exact path list, so `/etc/ssl` and `/root/.ssh` are refused too.
- `llm.base_url`, `tts.base_url` and `icecast.host` are validated on the way in
  (`netguard`): http/https only, no embedded credentials, no link-local /
  metadata endpoints. The Icecast host must be a bare hostname — it lands in
  `icecast://source:<password>@host`.
- `voices_dir` is not a config key at all any more: the housekeeping sweep
  deletes stale files in that directory, so a config-supplied path turned
  `POST /api/cache/clean` into an arbitrary-directory delete. The app-side voices
  directory is fixed at `$VDJ_DATA_DIR/voices`.
- `data/config.json` is written `0600` (it holds the Icecast passwords); it used
  to inherit the umask.
- `/api/health` is unauthenticated, so it memoises its probe results for a few
  seconds and strips absolute file paths from the payload.
- The WebSocket handshake counts failed credentials in the same throttle as the
  HTTP middleware, and the throttle keys on both the peer address and
  `X-Forwarded-For` (rotating the header alone no longer dodges it).

## Volume normalization

A real library spans a wide loudness range — 17 dB between the quietest and the
loudest file in the library this was built against — so a plain shuffle makes
loud tracks jump out and quiet ones disappear. Virtual DJ measures every track
once and then streams it at its own fixed gain:

```
gain = target_lufs − integrated_lufs                  # −16 − (−20.1) = +4.1 dB
gain = min(gain, true_peak_ceiling − true_peak_dbfs)  # never clip (wins over the floor)
gain = clamp(gain, min_gain_db, max_boost_db)         # never shout
```

The gain is **one number per song, applied as a constant multiplier for the whole
song** (`volume=XdB` in the encoder). There is no dynamic processing anywhere in
the air path: single-pass `loudnorm` adjusts the gain as it goes, which pumps
inside a song (quiet passages lifted), ramps in at every track start, and gave
the two sides of a crossfade different gains at the same moment — an audible
jump in the overlap. A clamp (max boost, min cut, true-peak ceiling) therefore
keeps the clamped fixed gain instead of handing the file to a dynamic chain: the
worst case is a very quiet or very loud track, never one that drifts.

Measurement is EBU R128 (`ffmpeg -af ebur128=peak=true`) over the **whole
file** and the result (integrated LUFS, true peak, gain) is cached per track, so
each file is measured once and re-measured only when the file or the settings
change. Over the reference library a whole-file pass is ~1.25 s per track with
one worker, so about 40 minutes for a 2,000-track folder and ~3 hours for 8,800;
raise *Workers* (or `VDJ_LOUDNESS_WORKERS`) to shorten it, and it effectively
costs nothing afterwards for new files. Analyzing only the first 120 s is still
available (`window_seconds: 120`) but it biases the gain: measured on 50 tracks
from this library, the 120 s window left 7 of them more than 1.5 dB off target
(worst +2.4 dB — a song audibly louder than its neighbours), while the whole
file leaves 0. Median deviation 0.6 dB → 0.0 dB.

The pass is **background and gradual**: a small nice'd worker pool drains the
"not measured yet" queue while the station keeps streaming, and each track
starts using its gain the moment it has been measured. A song that reaches the
air before the pass has reached it is **measured on demand right before it
plays** (one whole-file pass ≈ 1.25 s, done in the background while the previous
item is still on air, so the air never waits), so every song — not just the ones
the pass already covered — plays at one constant level for its whole length.
Because the queue is a database query, restarting the app resumes the pass
instead of starting over.

The web UI's **Volume normalization** card shows library-wide progress
(`6,772 of 10,158 measured (67%)` on the reference library — your numbers will
differ — with a live bar, the ETA and the last analyzed file) and puts each track's measured gain next to it in the library list. Its
buttons do different things:

| button | what it does |
|---|---|
| **Measure missing (N)** | analyzes only the tracks that have no measurement yet (new files, or a pass that never finished). Shows the pending count; disabled when there is nothing to do. |
| **Stop** | pauses the pass after the file being analyzed; it resumes where it left off. |
| **Re-analyze all** | *discards* every existing measurement and measures the whole library again (only needed after changing the analyzed window, or to refresh stale results). Asks for confirmation first. |

The pass also keeps running across restarts: progress lives in the database, not
in memory, so a container restart resumes the backlog instead of losing it.

| Setting (`loudness.*` in `data/config.json`) | Default | Meaning |
|---|---|---|
| `enabled` | `true` | `false` = songs play at their own recorded level (no gain applied) |
| `target_lufs` | `-16` | Perceived-loudness target for music |
| `true_peak_ceiling` | `-1.5` | Post-gain true-peak ceiling (dBTP) |
| `max_boost_db` | `6` | Never amplify a quiet track more than this |
| `min_gain_db` | `-12` | Never attenuate a track more than this |
| `window_seconds` | `0` | Seconds analyzed from the START of a file (0 = the whole song, recommended) |
| `workers` | `2` | Parallel analyses (each one is single-threaded); set `VDJ_LOUDNESS_WORKERS` in `.env` |
| `autostart` | `true` | Drain the queue at boot and after every scan |

Notes:

- The analyzed window is part of the measurement id stored per track, so
  changing `window_seconds` re-queues the whole library rather than mixing two
  different estimates. "Re-analyze everything" in the card does the same on
  demand.
- A shorter window is faster but wrong on any song whose loud part comes after
  the window: a 160 s track (quiet first 100 s, then loud) measured −20.6 LUFS
  over 120 s and −14.8 whole, so it got +4.6 dB instead of −1.2 dB and played
  5 dB over the target. Use `window_seconds: 0` (the default) for exact.
- Saving this card re-derives every stored gain from its measurement under the
  new settings (`loudness.recompute_gains()`): changing the target applies to
  the whole library at once instead of only to tracks measured afterwards.
- Files that cannot be decoded (or are silent) are marked measured with no gain:
  they keep the dynamic fallback and are never retried in a loop.
- A row whose file is gone from disk (a stale index) is stamped the same way and
  counted separately in the card — the next rescan removes such rows entirely.
- A file *too hot to normalize without clipping* (true peak so far above the
  ceiling that the allowed cut would make it inaudible) is also left on the
  dynamic fallback rather than boosted over the ceiling.
- **If ffmpeg itself is unusable** (missing, killed, timing out) the pass stops
  and says so in the card instead of marking the library as measured — the rows
  stay queued, so a working ffmpeg measures them later. The same applies when a
  measurement cannot be written to the database. *Re-analyze all* is not needed
  for either case.
- The DJ voice is deliberately excluded: every spoken clip comes from the same
  engine and voice, so its level is already consistent, and `dj.gain_db` remains
  the artistic trim. Music now meets it at a known target.

## Running as a service

```bash
sudo cp deploy/virtual-dj.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now virtual-dj
```

Edit `User=`, `WorkingDirectory=`, and the `ExecStart` path first.

## Architecture

| Module | Role |
|--------|------|
| `app/config.py` | `data/config.json` defaults + the env bridge (empty value = unset), path resolution (`DATA_DIR`, `voices_dir()` — fixed under `DATA_DIR` and not a config key, `ensure_dirs`) |
| `app/db.py` | SQLite schema and queries: tracks, play history, loudness, misses |
| `app/library.py` | Filesystem scan + tag extraction (mutagen); **every queue-level rule lives here** — `query_tracks`, `interleave_artists` (cap + gap), `artist_positions`, `repeat_window`, `program_size_for`, the theme list |
| `app/enrich.py` | MusicBrainz / Wikipedia lookups (language-aware, misses cached) |
| `app/ai_meta.py` | LLM-assisted metadata repair (romanisation, missing genres) |
| `app/websearch.py` | Fallback web lookups for metadata the APIs miss |
| `app/dj.py` | Prompt building, Ollama call, text shaping for the voice, audio mastering (loudnorm → mp3) |
| `app/tts_client.py` | The speech service's HTTP contract: capability cache, `/v1/speech`, `/v1/voices/{id}/install`, readable failure messages |
| `app/voices.py` | Thin front door for voice installs (first boot, CLI, web UI) |
| `app/ru_numbers.py` | Russian numerals in words, with the grammatical case the surrounding noun asks for |
| `app/scheduler.py` | The queue: themed programs, filtering, DJ cadence, DJ prefetch |
| `app/stream.py` | `Broadcaster` — ffmpeg encode, frame alignment, client fan-out, failure breaker |
| `app/loudness.py` | EBU R128 measurement, the worker pool, per-track gain |
| `app/icecast_server.py` | Renders `icecast.xml`, supervises the bundled Icecast2 |
| `app/icecast.py` / `app/icecast_metadata.py` | Relay pusher + now-playing metadata to Icecast |
| `app/maintenance.py` | Housekeeping: prunes the DJ cache, abandoned partials, bounded by `cache.*` |
| `app/textq.py` | Announcement text queue (what the DJ is about to say) |
| `app/server.py` | FastAPI: `/stream.mp3`, the REST API, WebSocket now-playing |
| `app/main.py` | Entry point (`python -m app.main`) |
| `web/` | Control panel (plain JS, no build step) |
| `tests/` | Pytest; the playlist rules have their own matrix script in the project skill |


### How the stream stays smooth

Three details do the heavy lifting, and all three are regression-tested:

- **Frame alignment.** Only complete MPEG frames are ever written to a client.
  Emitting a partial frame at a track boundary is what makes VLC report
  `Header missing` and stutter.
- **Burst on connect.** A new listener immediately receives a few seconds of
  buffered audio, so their client's network cache is full before playback
  starts instead of starving.
- **Pacing cushion.** The encoder stays a few seconds ahead of real time, so a
  scheduler hiccup or an ffmpeg spawn never starves a connected player.

The stream endpoint is a raw ASGI response on purpose — Starlette's
`StreamingResponse` disconnects idle-but-connected radio listeners.

## Development

```bash
.venv/bin/python -m pytest tests/ -q      # 320 tests, ~3.5 minutes
```

The suite covers tag parsing, DJ prompt/fact grounding, scheduler cadence and
prefetching, voice downloading, loudness measurement, the env→config contract
(a subprocess import with the exact environment compose produces), the
maintenance sweep (including what must never be pruned), and end-to-end
streaming against a real server — decoding the live stream with ffmpeg across
forced track switches to assert zero decode errors. Tests use temp directories
and never touch your library.

> Run it through the venv interpreter (as above) rather than a bare `pytest`:
> this repo shares a workspace with other projects, and a bare `pytest` can pick
> up their config and fail on collection.

## License

MIT
