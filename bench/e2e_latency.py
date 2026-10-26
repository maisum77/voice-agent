#!/usr/bin/env python3
"""Phase-5 exit gate: end-to-end latency and barge-in stop, measured.

Runs the real phase-5 pipeline (pipecat + Silero VAD stop 0.2 s + Smart
Turn v3 + pinned local Moonshine + an OpenAI-compatible brain + the
phase-4 NeuTTS Air voice) against scripted utterances injected through a
synthetic mic in wall-time cadence, and scores the chapter-9 events:

    e2e p50/p95     playback_start minus vad_end   (gate: p95 <= 2.5 s)
    stage rows      stt / turn-to-llm / first-audio per turn
    barge-in stop   InterruptionFrame latency after the speech onset that
                    caused it, during playback (gate: <= 0.30 s). This is
                    the stop-signal dispatch; the *hardware* flush number
                    re-gates on the Linux target in the phase-7 loopback.

Dev-box honesty (README deltas): the brain behind the endpoint is
whatever is serving --brain-url (default: llama-server with the phase-6
Q6_K GGUF; dev fallback: mlx_lm on the merged checkpoint), and injection
is synthetic rather than the phase-1 loopback.

    .venv/bin/python bench/e2e_latency.py --turns 6
    .venv/bin/python bench/e2e_latency.py --turns 6 --barge --barge-turn 3
    make e2e        # brain must already be up: make serve-llm
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.rt.agent import DEFAULT_SYSTEM_PROMPT, build_pipeline  # noqa: E402

E2E_BUDGET = 2.50
BARGE_BUDGET = 0.30


def health_check(base_url: str) -> str:
    """The brain must already be up; fail loud with the fix, not late."""
    import requests

    try:
        r = requests.get(f"{base_url.rstrip('/')}/models", timeout=5)
        r.raise_for_status()
        ids = [m["id"] for m in r.json().get("data", [])]
    except Exception as exc:
        raise RuntimeError(
            f"brain not reachable at {base_url} ({exc.__class__.__name__}: {exc})"
            "\nstart it with:"
            "\n    make serve-llm    # llama-server with the shipped Q6_K GGUF"
            "\n    make serve-mlx    # dev fallback: mlx_lm on the merged checkpoint"
        ) from exc
    return ids[0] if ids else "default"


def render_prompts(texts: list[str], cache_dir: Path) -> list[np.ndarray]:
    """say -> 16 kHz mono float32 PCM, cached per prompt (fail loud)."""
    import soundfile as sf

    cache_dir.mkdir(parents=True, exist_ok=True)
    wavs = []
    for text in texts:
        stem = hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]
        path = cache_dir / f"u-{stem}.wav"
        if not path.exists():
            res = subprocess.run(
                [
                    "say", "-v", "Daniel", "-r", "190",
                    "--data-format=LEI16@16000", "-o", str(path), text,
                ],
                capture_output=True, text=True,
            )
            if res.returncode != 0 or not path.exists():
                raise RuntimeError(f"say failed for {text[:40]!r}: {res.stderr[:300]}")
        wav, sr = sf.read(str(path), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != 16000:
            raise RuntimeError(f"prompt cache {path} is {sr} Hz, expected 16000")
        wavs.append(wav)
    return wavs


class TurnTracker:
    """Consumes tap rows into per-turn records; a turn is one conversation beat.

    A record opens on the beat's opener rows (``stt_final`` can precede the
    first ``vad_end``: the segmented STT flushes upstream before the VAD's
    stop event travels downstream) and closes "settled", a slack after the
    record's last row - pipecat's audio-context playback keeps pushing audio
    after ``reply_end``, so closing there would drop the turn's own
    ``playback_start``.

    Barge-in needs care because ``InterruptionFrame`` is broadcast at every
    speech onset (it is the turn-start stop signal, playing reply or not).
    Attribution is therefore arm-then-confirm: a stop signal that arrives
    while this turn's reply still exists in an audible stage ARMS the record
    and pairs it with the causing burst's onset. The barge is confirmed when
    the reply is provably cut, and the bench can prove it without any
    confirm window while the reply was playing: the audio context drains
    pushed chunks at realtime, so if queued audio still lies ahead of the
    playhead at frame time (``playback_start + sum(audio_secs) > frame``),
    the stop signal aborted that backlog - convict on the spot. A record
    that was NOT playing resolves either on the cancel's empty ``reply_end``
    (pipecat emits it ~20 ms after the stop signal during cancel cleanup)
    or past ``BARGE_CONFIRM``. A stop signal that finds a fully drained
    reply (nothing left to abort) is a false alarm: the pair is discarded
    and the record still closes "answered".
    """

    SETTLE_SLACK = 2.00      # reply_end + quiet before a record closes. Must
                             # cover the real reply_end -> first-audio lag:
                             # with the fast llama-server brain the TTS leg
                             # is entered at reply_end and its first chunk
                             # lands ~1.1-1.4 s later (measured on this box),
                             # so the old 0.65 s closed the record before the
                             # playback_start it was waiting for.
    ONSET_BURST_GAP = 0.50   # a farther onset starts a new speech burst
    PLAYING_TOL = 0.80       # max audio-row gap of an actively playing reply
    BARGE_CONFIRM = 2.50     # an armed record unresolved this long closes
                             # (convict if the stream never produced text,
                             # discard the pair if the reply had finished)
    TAIL_WINDOW = 1.00       # audio rows this long after a barge are its tail
    CUT_EPS = 0.10           # playhead optimism: abort backlog this small ==
                             # "drained" (mic/async slop) -> not a cut
    QUIET = 0.50             # event stream this quiet -> prompt is done

    def __init__(self):
        self.turns: list[dict] = []
        self._cur: dict | None = None
        self._last_onset: float | None = None
        self._last_feed = time.monotonic()
        self.pending_barge: list[dict] = []

    def _open_if_needed(self) -> None:
        if self._cur is None:
            self._cur = {}

    def _close(self, note: str) -> None:
        if self._cur is not None:
            self._cur["note"] = note
            self.turns.append(self._cur)
            self._cur = None

    def _confirm_barged(self, cur: dict) -> None:
        """Convict the armed record: its reply was cut by the barge."""
        pair = cur.pop("_pair")
        cur["interrupted"] = pair["frame"]
        # Keep whatever text the reply had streamed (the cut is recorded by
        # "interrupted"/the note, not by blanking the text).
        cur.setdefault("reply_text", "")
        # A pre-audio cancel (reply still generating, nothing was playing)
        # has no stop metric - the record is barged but yields no pair.
        if cur.get("playback_start") is not None:
            self.pending_barge.append(pair)
        self._close("barged-in")

    def _settle(self) -> None:
        """Wall-clock driven closes: settled answers + armed-record resolution."""
        cur = self._cur
        if cur is None:
            return
        now = time.monotonic()
        armed_at = cur.get("_armed_at")
        if armed_at is not None:
            # Armed records never settle to answered on the drain: a stop
            # signal interrupted this reply, so its fate is cut-evidence
            # either collected already (rare) or still pending. Resolve on
            # the confirm window: convict when the reply never produced
            # text (mid-generation cut), discard the pair when it finished
            # before the stop signal found it (false alarm).
            if now - armed_at > self.BARGE_CONFIRM:
                if cur.get("reply_end") is None or cur.get("reply_text") in (None, ""):
                    self._confirm_barged(cur)
                else:
                    cur.pop("_pair", None)
                    cur.pop("_armed_at", None)
                    self._close("answered")
            return
        if cur.get("reply_end") is not None:
            last = max(cur.get("last_audio", cur["reply_end"]),
                       cur.get("_last_row", cur["reply_end"]))
            if now - last > self.SETTLE_SLACK:
                self._close("answered")

    def feed(self, row: dict) -> None:
        ev, t = row["event"], row["t"]
        self._last_feed = time.monotonic()
        if self._cur is not None:
            self._cur["_last_row"] = t
        if ev == "speech_onset":
            # Several processors re-push each onset within a burst (keep
            # the burst's earliest); a distant onset starts the next burst.
            if self._last_onset is None or t - self._last_onset > self.ONSET_BURST_GAP:
                self._last_onset = t
            else:
                self._last_onset = min(self._last_onset, t)
        if ev in ("stt_final", "vad_end", "reply_start"):
            # A further stt_final on an ARMED record is the barger's own
            # turn landing: convict the cut and give it a fresh record.
            # Exception: the stop signal found a reply that had already
            # ENDED and drained (end frame pre-arm, playhead past the
            # backlog) - then nothing was actively playing and the barge is
            # a plain turn transition: close the record "answered" without
            # a pair and open the fresh one for the barger.
            cur = self._cur
            if ev == "stt_final" and cur is not None and cur.get("_armed_at") is not None:
                pre_end = cur.get("reply_end")
                drained = pre_end is not None and (
                    cur.get("playback_start") is None
                    or cur.get("playback_start") + cur.get("_audio_secs", 0.0)
                        - cur["_armed_at"] <= self.CUT_EPS
                )
                if drained:
                    cur.pop("_pair", None)
                    cur.pop("_armed_at", None)
                    self._close("answered")
                else:
                    self._confirm_barged(cur)
            self._open_if_needed()
        cur = self._cur
        if cur is None:
            # Opener-less rows belong to no beat; tts_audio right after a
            # confirmed barge is the playback tail the stop cut off.
            if ev == "tts_audio" and self.pending_barge:
                pair = self.pending_barge[-1]
                if 0 <= t - pair["frame"] < self.TAIL_WINDOW:
                    pair["tail"] = max(pair.get("tail", t), t)
            return
        if ev == "stt_final":
            cur.setdefault("stt_final", t)
        elif ev == "vad_end":
            cur.setdefault("vad_end", t)
        elif ev == "reply_start":
            cur.setdefault("reply_start", t)
        elif ev == "llm_first_token":
            cur.setdefault("llm_first", t)
        elif ev == "first_sentence":
            cur.setdefault("first_sentence", t)
        elif ev == "tts_audio":
            if cur.get("playback_start") is None and "reply_start" in cur:
                cur["playback_start"] = t
            # Observers re-push each chunk; each hop lands on its own ts a
            # fraction of a millisecond apart, so dedup on bytes + a near-ts
            # window, not exact equality. The audio context drains pushed
            # chunks at realtime, so this unique byte backlog is the reply's
            # remaining audio as far as the bench can observe it (the
            # physical playhead re-gates phase 7).
            nbytes = row.get("bytes")
            seen = cur.setdefault("_audio_seen", [])
            dup = any(b == nbytes and abs(t - ts) < 0.02 for (ts, b) in seen)
            if not dup:
                seen.append((t, nbytes))
                try:
                    b2 = int(nbytes or 0)
                except (TypeError, ValueError):
                    b2 = 0
                cur["_audio_secs"] = cur.get("_audio_secs", 0.0) + b2 / 2 / 16000.0
            cur["last_audio"] = max(cur.get("last_audio", t), t)
        elif ev == "reply_end":
            # The LLM is done; the audio context may still be draining, so
            # the record closes via the settle check, not here.
            text = row.get("text", "")
            cur.setdefault("reply_text", "")
            if cur.get("reply_text") == "":
                cur["reply_text"] = text
            if cur.get("_armed_at") is not None and cur.get("reply_end") is None:
                # The FIRST end frame after the stop signal is the cancel's
                # flush: the response aggregator was still streaming, so the
                # reply provably got cut (its text may be empty or a
                # partial sentence like "I" - both count).
                self._confirm_barged(cur)
                return
            cur.setdefault("reply_end", t)
        elif ev == "interruption_frame":
            equipped = (
                cur is not None
                and "reply_start" in cur
                and cur.get("_armed_at") is None
                and not (
                    cur.get("reply_end") is not None
                    and cur.get("last_audio") is not None
                    and t - cur["last_audio"] > self.PLAYING_TOL
                )
            )
            if equipped:
                cur["_armed_at"] = t
                cur["_pair"] = {"speech": self._last_onset, "frame": t}
                pb = cur.get("playback_start")
                if pb is not None:
                    # The stop signal interrupted a playing reply: if queued
                    # audio still lies ahead of the playhead, the stop
                    # provably aborted it - convict on the spot (and dump
                    # nothing into a confirm window that a settle could win).
                    dropped = pb + cur.get("_audio_secs", 0.0) - t
                    if dropped > self.CUT_EPS:
                        cur["_pair"]["dropped"] = dropped
                        self._confirm_barged(cur)

    async def wait_quiet(self, timeout: float) -> None:
        """Resolve every record and wait for the event stream to go quiet.

        The driver waits on this after each scripted prompt so the records
        closed since its snapshot all belong to that prompt (a say prompt
        with an audible sentence pause legitimately produces more than one
        user turn - and so does a barge-in).
        """
        deadline = time.monotonic() + timeout
        while True:
            self._settle()
            if self._cur is None and time.monotonic() - self._last_feed > self.QUIET:
                return
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"events never went quiet within {timeout:.0f}s "
                    f"(open record: {self._cur})"
                )
            await asyncio.sleep(0.02)

    async def wait_playback(self, timeout: float) -> float:
        """The playback_start of the *open* record (barge scheduling)."""
        deadline = time.monotonic() + timeout
        while True:
            cur = self._cur
            if cur is not None and cur.get("playback_start") is not None:
                return cur["playback_start"]
            if time.monotonic() > deadline:
                raise TimeoutError("playback started? not observed in time")
            await asyncio.sleep(0.02)


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    k = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return xs[k]


def print_turn(i: int, turn: dict, prefix: str = "") -> None:
    vad = turn.get("vad_end")
    pb = turn.get("playback_start")
    stt = turn.get("stt_final")
    llm = turn.get("llm_first")
    sent = turn.get("first_sentence")
    line = f"  turn {i:>2}{prefix}:"
    if vad is not None and pb is not None:
        line += f" e2e {pb - vad:5.2f}s"
        if stt is not None:
            line += f" | stt {stt - vad:4.2f}"
        if llm is not None and stt is not None:
            line += f" llm {llm - stt:4.2f}"
        if sent is not None and pb is not None:
            line += f" audio {pb - sent:4.2f}"
    else:
        line += " rows incomplete: " + ", ".join(
            k for k in ("vad_end", "playback_start") if turn.get(k) is None
        )
    if turn.get("interrupted") is not None and pb is not None:
        line += f"  barged at +{turn['interrupted'] - pb:.2f}s of playback"
    print(line, flush=True)
    text = turn.get("reply_text", "")
    if text:
        print(f"           reply: {text[:90]!r}", flush=True)


async def run(args) -> int:
    from pipecat.pipeline.task import PipelineWorker
    from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
    from pipecat.workers.runner import WorkerRunner

    from pipeline.rt.probes import EventTap, SynthMicSource

    model_id = health_check(args.brain_url)
    if args.brain_model == "auto":
        args.brain_model = model_id
    print(f"brain up: {model_id} at {args.brain_url}", flush=True)

    prompts = json.loads((ROOT / args.prompts).read_text())["prompts"][: args.turns]
    texts = [p["user"] for p in prompts]
    outdir = ROOT / args.out
    outdir.mkdir(parents=True, exist_ok=True)
    events_path = outdir / "events.jsonl"
    if events_path.exists():
        events_path.unlink()

    class _PassThroughSink(FrameProcessor):
        """The bench tail: passes frames through so bot_agg stays last.

        Base ``FrameProcessor.process_frame`` does NOT forward frames; a
        forwarding body is required or StartFrame never reaches the end
        and the worker kills the pipeline after its start timeout.
        """

        async def process_frame(self, frame, direction=FrameDirection.DOWNSTREAM):
            await super().process_frame(frame, direction)
            await self.push_frame(frame, direction)

    print("loading local weights (Moonshine base, NeuTTS Air voice) ...", flush=True)
    t0 = time.monotonic()
    from pipeline.rt.neutts_service import NeuttsAirService

    tts = NeuttsAirService()
    await asyncio.to_thread(tts.warmup)
    print(f"  voice warm in {time.monotonic() - t0:.1f}s", flush=True)

    pcm = render_prompts(texts, ROOT / "bench/audio/saycache")
    print(f"  {len(pcm)} prompts rendered (say Daniel @16 kHz)", flush=True)

    mic = SynthMicSource()
    tracker = TurnTracker()

    pipeline, context, user_agg, guard, bot_agg = build_pipeline(
        head=mic,
        tail=_PassThroughSink(name="sink"),
        brain_base_url=args.brain_url,
        brain_model=args.brain_model,
        system_prompt=args.system_prompt,
        tts=tts,
    )
    # Serious handling is wired inside build_pipeline; the bench adds the
    # turn-stop marker only.
    user_agg.add_event_handler(
        "on_user_turn_stopped",
        lambda _agg, *_a, **_kw: tap.emit("turn_complete"),
    )

    # The tap collects reply text from the guard's (cleaned) push only -
    # the LLM's raw and the TTS's forwarded copies would double-count.
    tap = EventTap(events_path, llm_from=guard)

    async def _feed():
        while True:
            tracker.feed(await tap._q.get())

    worker = PipelineWorker(pipeline, observers=[tap], name="e2e-bench")
    runner = WorkerRunner()
    await runner.add_workers(worker)
    feed_task = asyncio.create_task(_feed())
    run_task = asyncio.create_task(runner.run())
    await asyncio.sleep(1.0)  # let StartFrame cross the pipeline
    mic.start()

    stop_speak = False
    scored_e2e: list[float] = []
    prev_snapshot = 0
    try:
        for i, prompt in enumerate(prompts):
            snapshot = len(tracker.turns)
            if not stop_speak:
                await mic.speak(pcm[i])
                await mic.silence(0.8)
            stop_speak = False

            if args.barge and i == args.barge_turn:
                # The moment this turn's playback begins, wait --barge-delay
                # into it, then speak the next prompt: its onset IS the barge.
                async def _inject():
                    playback = await tracker.wait_playback(args.turns_timeout)
                    delay = (playback + args.barge_delay) - time.monotonic()
                    if delay > 0:
                        await asyncio.sleep(delay)
                    tap.emit("barge_speech")
                    await mic.speak(pcm[(i + 1) % len(pcm)])
                    await mic.silence(1.0)

                await asyncio.create_task(_inject())
                stop_speak = True  # prompt i+1 was already spoken as the barge

            try:
                await tracker.wait_quiet(args.turns_timeout)
            except TimeoutError as exc:
                print(f"\nFAIL prompt {i}: {exc}", flush=True)
                print("  tail of the event log:", flush=True)
                for ln in events_path.read_text().splitlines()[-8:]:
                    print(f"    {ln}", flush=True)
                return 1

            # All records closed since the snapshot belong to this prompt
            # (a say prompt with an audible sentence pause legitimately
            # produces two user turns; the barge speech adds a third beat).
            prompt_records = tracker.turns[snapshot:]
            scored = 0
            for j, turn in enumerate(prompt_records):
                barged = turn.get("interrupted") is not None
                label = "" if len(prompt_records) == 1 else f".{j}"
                print_turn(
                    i, turn,
                    prefix=label + (" (barged)" if barged else ""),
                )
                vad, pb = turn.get("vad_end"), turn.get("playback_start")
                if vad is not None and pb is not None and scored == 0:
                    scored_e2e.append(pb - vad)
                    turn["_scored"] = True  # so the credit scan cannot double-count
                    scored += 1
            if not prompt_records:
                if args.barge and i == args.barge_turn + 1:
                    # This prompt's utterance WAS the barge-in, so no record
                    # opened in its own window; the barge reply closed inside
                    # the barge turn's wait. Credit its first not-yet-scored
                    # answered record to the e2e pool so the barge leg still
                    # reports the same pool length as the plain run.
                    credited = None
                    for off, turn in enumerate(tracker.turns[prev_snapshot:]):
                        vad, pb = turn.get("vad_end"), turn.get("playback_start")
                        if (
                            not turn.get("_scored")
                            and turn.get("note") == "answered"
                            and vad is not None
                            and pb is not None
                        ):
                            turn["_scored"] = True
                            scored_e2e.append(pb - vad)
                            credited = (off, pb - vad)
                            break
                    if credited is None:
                        print(f"  prompt {i:>2}: answered inside prompt "
                              f"{args.barge_turn}'s barge rows", flush=True)
                    else:
                        print(f"  prompt {i:>2}: answered by prompt "
                              f"{args.barge_turn}'s barge reply "
                              f"(pool += {credited[1]:.2f}s)", flush=True)
                else:
                    print(f"  prompt {i:>2}: no turns observed", flush=True)
            prev_snapshot = snapshot

        # ---- gate numbers -------------------------------------------------
        stops = [
            {"stop": b["frame"] - b["speech"], "tail": b.get("tail")}
            for b in tracker.pending_barge
            if b.get("frame") is not None and b.get("speech") is not None
        ]

        print("\n--- phase-5 gate ---", flush=True)
        checks: list[tuple[str, float, float]] = []
        e2e_p50 = pct(scored_e2e, 0.50) if scored_e2e else float("nan")
        e2e_p95 = pct(scored_e2e, 0.95) if scored_e2e else float("nan")
        print(f"e2e            p50 {e2e_p50:5.2f}s  p95 {e2e_p95:5.2f}s  "
              f"(budget p95 <= {E2E_BUDGET:.2f} s)", flush=True)
        checks.append(("e2e_p95", e2e_p95, E2E_BUDGET))
        if stops:
            dispatch = [s["stop"] for s in stops]
            d50, d95 = pct(dispatch, 0.50), pct(dispatch, 0.95)
            print(f"barge stop     p50 {d50:.3f}s  p95 {d95:.3f}s  "
                  f"(budget <= {BARGE_BUDGET:.2f} s)  "
                  f"[n={len(dispatch)}, dispatch = frame - onset]", flush=True)
            auds = [b["tail"] - b["speech"] for b in tracker.pending_barge
                    if b.get("tail") is not None]
            if auds:
                print(f"audio stop     p50 {pct(auds, 0.50):.3f}s  "
                      f"p95 {pct(auds, 0.95):.3f}s  "
                      "[playback silence point; hardware re-gates phase 7]",
                      flush=True)
            cuts = [b.get("dropped") for b in tracker.pending_barge
                    if b.get("dropped") is not None]
            if cuts:
                print(f"audio cut     p50 {pct(cuts, 0.50):.2f}s  "
                      f"p95 {pct(cuts, 0.95):.2f}s of queued speech aborted "
                      "[push-model bench; the physical stop re-gates phase 7]",
                      flush=True)
            if args.barge:
                checks.append(("barge_stop_p95", d95, BARGE_BUDGET))
        elif args.barge:
            print("barge stop     NO PAIRS OBSERVED (about as loud as it gets)",
                  flush=True)
            checks.append(("barge_stop_p95", float("nan"), BARGE_BUDGET))
        ok = all(not np.isnan(v) and v <= budget for _, v, budget in checks)
        verdict = "PASS" if ok else "FAIL"
        print(f"gate: {verdict}   ({len(scored_e2e)} prompts scored -> "
              f"{events_path})", flush=True)
        return 0 if ok else 1
    finally:
        # Teardown writes its own failure modes: cancel the workers first,
        # then stop the mic (whose pushes would block on a dead pipeline),
        # then close the tap so late rows still land in the log.
        run_task.cancel()
        feed_task.cancel()
        await asyncio.gather(run_task, feed_task, return_exceptions=True)
        try:
            await asyncio.wait_for(mic.stop(), timeout=2.0)
        except (asyncio.TimeoutError, TimeoutError):
            pass
        tap.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="phase-5 e2e + barge-in gate")
    ap.add_argument("--brain-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--brain-model", default="auto",
                    help="'auto' resolves the served model from /v1/models")
    ap.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    ap.add_argument("--prompts", default="bench/audio/prompts_en.json")
    ap.add_argument("--turns", type=int, default=6)
    ap.add_argument("--out", default="bench/e2e")
    ap.add_argument("--turns-timeout", type=float, default=30.0,
                    help="per-turn completion timeout (s)")
    ap.add_argument("--barge", action="store_true",
                    help="inject speech during the --barge-turn's playback")
    ap.add_argument("--barge-turn", type=int, default=3)
    ap.add_argument("--barge-delay", type=float, default=0.6,
                    help="seconds into playback before the barge speech")
    args = ap.parse_args()
    try:
        return asyncio.run(run(args))
    except KeyboardInterrupt:
        return 130
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
