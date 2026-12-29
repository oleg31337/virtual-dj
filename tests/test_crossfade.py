"""Crossfades: the knobs, the cut that feeds them, and the mix they produce.

Two things can silently ruin a crossfade and both are pinned here:

* cutting the outgoing item at a *guessed* length (a VBR header that lies by a
  minute would truncate real music) — so only a measured length may cut;
* an ``acrossfade`` that refuses its inputs and emits **nothing** (a `-ss`-seeked
  MP3 tail is a frame short of the arithmetic). The command therefore pads and
  trims the tail to exactly the fade length, and the last test here proves the
  rendered overlap really contains both files at once.

The tone analysis is a Goertzel filter: no numpy in the project's environment.
"""

from __future__ import annotations

import math
import subprocess
import struct
import wave

import pytest

from app import config, stream


def _connect_settings(monkeypatch, song: float, dj_fade: float) -> None:
    """Make the two knobs whatever the test needs, whatever the file says."""
    values = {"stream.crossfade_s": song, "dj.crossfade_s": dj_fade}
    monkeypatch.setattr(config, "get", lambda path, default=None: values.get(path, default))


def test_the_setting_for_a_boundary_is_choosen_by_who_is_on_either_side():
    song, dj_fade = 3.0, 0.5
    assert stream.Broadcaster._fade_for("track", "track", song, dj_fade) == song
    assert stream.Broadcaster._fade_for("track", "dj", song, dj_fade) == dj_fade
    assert stream.Broadcaster._fade_for("dj", "track", song, dj_fade) == dj_fade
    assert stream.Broadcaster._fade_for("dj", "dj", song, dj_fade) == dj_fade


def test_the_edges_of_the_station_get_no_fade():
    """Nothing before the first item or after the last one to overlap with."""
    assert stream.Broadcaster._fade_for(None, "track", 3.0, 0.5) == 0.0
    assert stream.Broadcaster._fade_for("track", "", 3.0, 0.5) == 0.0


def test_the_knobs_are_clamped_and_junk_is_harmless(monkeypatch):
    _connect_settings(monkeypatch, 99.0, -4.0)
    song, dj_fade = stream.BROADCASTER._fade_settings()
    assert song == stream.CROSSFADE_MAX_S
    assert dj_fade == 0.0

    monkeypatch.setattr(config, "get", lambda path, default=None: "abc")
    song, dj_fade = stream.BROADCASTER._fade_settings()
    assert (song, dj_fade) == (2.0, 0.5)  # the documented defaults


def test_zero_means_a_hard_cut():
    assert stream.Broadcaster._fade_for("track", "track", 0.0, 0.0) == 0.0


def test_a_prelude_builds_a_two_input_mix():
    args = stream.BROADCASTER._encode_args(
        "/music/next.mp3", gain_db=None,
        prelude={"path": "/music/prev.mp3", "offset": 178.5, "fade": 2.0,
                 "prev_gain_db": -3.0},
    )
    joined = " ".join(args)
    assert "-ss 178.500" in joined
    assert "/music/prev.mp3" in joined and "/music/next.mp3" in joined
    assert "acrossfade=d=2.000" in joined
    # Equal-POWER curve. The default tri/tri is equal gain: two different songs
    # are uncorrelated, so the middle of the overlap measured -2.9 dB through
    # this encoder (an audible dip at every track change). qsin/qsin measured
    # flat, 0.0 dB, across the whole overlap.
    assert "c1=qsin:c2=qsin" in joined
    assert "-filter_complex" in joined and "-map [out]" in joined
    # The guard without which acrossfade emits nothing at all on a seeked tail.
    assert "apad=pad_dur=2.000" in joined and "atrim=duration=2.000" in joined
    # One ffmpeg, one continuous encode: no second process means no gap.
    assert args.count("ffmpeg") == 1


def test_without_a_prelude_the_command_is_the_plain_encoder():
    args = stream.BROADCASTER._encode_args("/music/one.mp3", gain_db=-2.0)
    joined = " ".join(args)
    assert "acrossfade" not in joined
    assert "-filter_complex" not in joined
    assert joined.count("-i ") == 1
    assert "volume=-2.00dB" in joined


def test_an_unmeasured_file_is_never_cut():
    """A VBR header can be minutes off; guessing would truncate the song."""
    b = stream.Broadcaster()
    assert b._crossfade_due("/nowhere/unknown.mp3", 100.0, 3.0, "track", None) is False
    assert b._handoff is None


def test_a_measured_file_hands_its_tail_over(tmp_path):
    track = tmp_path / "t.mp3"
    track.write_bytes(b"\0" * 1024)
    b = stream.Broadcaster()
    b._remember_duration(str(track), 200.0)
    assert b._crossfade_due(str(track), 190.0, 3.0, "track", -2.5) is False
    assert b._crossfade_due(str(track), 197.0, 3.0, "track", -2.5) is True
    handoff = b._handoff
    assert handoff is not None
    assert handoff["offset"] == pytest.approx(197.0)
    assert handoff["fade"] == pytest.approx(3.0)
    assert handoff["prev_gain_db"] == -2.5
    assert handoff["path"] == str(track)


def test_a_track_too_short_to_give_a_tail_is_left_alone(tmp_path):
    track = tmp_path / "short.mp3"
    track.write_bytes(b"\0" * 64)
    b = stream.Broadcaster()
    b._remember_duration(str(track), 4.0)
    assert b._crossfade_due(str(track), 3.9, 3.0, "track", None) is False


def test_a_replaced_file_is_measured_again(tmp_path):
    """The length belongs to the file on disk, not to the path."""
    track = tmp_path / "t.mp3"
    track.write_bytes(b"\0" * 1024)
    b = stream.Broadcaster()
    b._remember_duration(str(track), 200.0)
    assert b.known_duration(str(track)) == pytest.approx(200.0)
    track.write_bytes(b"\0" * 2048)  # a rescan replaced it
    assert b.known_duration(str(track)) is None


# --- the real thing: render a fade and listen to it -----------------------

RATE = 44100
PREV_HZ, NEXT_HZ = 440.0, 990.0


def _tone(path, hz: float, seconds: float) -> None:
    frames = bytearray()
    for n in range(int(seconds * RATE)):
        sample = int(12000 * math.sin(2 * math.pi * hz * n / RATE))
        frames += struct.pack("<h", sample) * 2  # stereo
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(2)
        fh.setsampwidth(2)
        fh.setframerate(RATE)
        fh.writeframes(bytes(frames))


def _mp3(wav_path, mp3_path) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(wav_path),
         "-c:a", "libmp3lame", "-b:a", "128k", str(mp3_path)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def _amplitude(samples, hz: float) -> float:
    """Goertzel: how much of ``hz`` is in ``samples`` (0..1)."""
    n = len(samples)
    if not n:
        return 0.0
    k = int(0.5 + n * hz / RATE)
    w = 2.0 * math.pi * k / n
    coeff = 2.0 * math.cos(w)
    s1 = s2 = 0.0
    for value in samples:
        s0 = value + coeff * s1 - s2
        s2, s1 = s1, s0
    power = s1 * s1 + s2 * s2 - coeff * s1 * s2
    return 2.0 * math.sqrt(max(0.0, power)) / n


@pytest.fixture(scope="module")
def tones(tmp_path_factory):
    directory = tmp_path_factory.mktemp("tones")
    previous, upcoming = directory / "prev.mp3", directory / "next.mp3"
    _tone(directory / "prev.wav", PREV_HZ, 4.0)
    _tone(directory / "next.wav", NEXT_HZ, 4.0)
    _mp3(directory / "prev.wav", previous)
    _mp3(directory / "next.wav", upcoming)
    return previous, upcoming


def test_the_rendered_overlap_really_contains_both_files(tones, monkeypatch):
    """The measurement this feature exists for: two files audible at once."""
    previous, upcoming = tones
    _connect_settings(monkeypatch, 2.0, 0.5)
    fade = 2.0
    total = stream._probe_seconds(str(previous))
    assert total and total > fade
    args = stream.BROADCASTER._encode_args(
        str(upcoming), gain_db=None,
        prelude={"path": str(previous), "offset": total - fade, "fade": fade,
                 "prev_gain_db": None},
    )
    proc = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.returncode == 0, proc.stderr.decode()[-800:]
    mp3 = proc.stdout
    assert len(mp3) > 10_000, f"the encoder produced nothing: {proc.stderr[-400:]}"

    pcm = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", "pipe:0", "-ac", "1", "-ar", str(RATE),
         "-f", "s16le", "-"],
        input=mp3, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    ).stdout
    samples = [int.from_bytes(pcm[i:i + 2], "little", signed=True) / 32768.0
               for i in range(0, min(len(pcm), 8 * RATE * 2), 2)]

    def window(start: float, length: float = 0.4):
        lo = int(start * RATE)
        return samples[lo:lo + int(length * RATE)]

    # Middle of the fade: both tones must be there, roughly equally loud.
    middle = window(fade / 2)
    assert _amplitude(middle, PREV_HZ) > 0.02, "the outgoing tail is missing"
    assert _amplitude(middle, NEXT_HZ) > 0.02, "the incoming head is missing"
    # Well after it: only the incoming track.
    after = window(fade + 1.0)
    assert _amplitude(after, NEXT_HZ) > 0.02
    assert _amplitude(after, PREV_HZ) < 0.01, "the old song is still bleeding in"


def test_the_measured_length_is_honest_for_every_format(tmp_path, has_ffmpeg):
    """The crossfade cuts a track at (measured length - fade), so a wrong length
    either truncates the song or cancels the fade. Counting packets and
    multiplying by one MP3 frame size is only right for 44.1 kHz layer III:
    measured against ffmpeg's own decode, FLAC and WAV came out 4x SHORT (a 20 s
    track handed its tail over at 3 s) and OGG/AAC/Opus 13-20% long (so those
    boundaries never faded at all). The length has to come from a decode."""
    wav = tmp_path / "src.wav"
    _tone(wav, 440.0, 4.0)
    cases = {
        "mp3": ["-c:a", "libmp3lame", "-b:a", "128k", "-write_xing", "0"],
        "flac": ["-c:a", "flac"],
        "ogg": ["-c:a", "libvorbis"],
        "m4a": ["-c:a", "aac"],
        "wav": ["-c:a", "pcm_s16le"],
    }
    for ext, args in cases.items():
        out = tmp_path / f"t.{ext}"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), *args, str(out)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        measured = stream._probe_seconds(str(out))
        assert measured is not None, ext
        assert abs(measured - 4.0) < 0.35, (ext, measured)


def test_a_file_that_cannot_be_decoded_has_no_length(tmp_path):
    junk = tmp_path / "junk.mp3"
    junk.write_bytes(b"not audio at all")
    assert stream._probe_seconds(str(junk)) is None
