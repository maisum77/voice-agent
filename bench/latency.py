"""Score a voice-pipeline latency event log against the plan chapter 9 gates.

Reads the JSONL event stream written by the realtime loop and computes the
acceptance metrics from table 10 of the architecture plan:

    e2e p50 / p95        playback_start minus vad_end      pass <= 1.8 s / 2.5 s
    stt finalise         stt_final minus vad_end           pass <= 0.35 s
    llm first token      llm_first_token minus stt_final  pass <= 0.55 s
    first sentence       first_sentence - llm_first_token pass <= 0.55 s
    tts first chunk      tts_first_chunk - first_sentence pass <= 0.45 s

Usage:
    python bench/latency.py bench/voice_events.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path


STAGE_BUDGETS = {
    "e2e_p50": 1.8,
    "e2e_p95": 2.5,
    "stt_finalise": 0.35,
    "llm_first_token": 0.55,
    "first_sentence": 0.55,
    "tts_first_chunk": 0.45,
}


def load_events(path: Path) -> list:
    events = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            events.append(json.loads(line))
    return events


def split_turns(events: list) -> list:
    turns = []
    current = None
    for e in events:
        if e.get("event") == "vad_end":
            current = {"vad_end": e, "events": [e]}
            turns.append(current)
        elif current is not None:
            current["events"].append(e)
    return turns


def turn_metrics(turn: dict) -> dict:
    by_name = {}
    for e in turn["events"]:
        by_name[e.get("event")] = e
    metrics: dict = {}
    if "vad_end" in by_name and "playback_start" in by_name:
        metrics["e2e_s"] = round(by_name["playback_start"]["t"] - by_name["vad_end"]["t"], 3)
    stage_map = [
        ("stt_finalise", "stt_final", "vad_end"),
        ("llm_first_token", "llm_first_token", "stt_final"),
        ("first_sentence", "first_sentence", "llm_first_token"),
        ("tts_first_chunk", "tts_first_chunk", "first_sentence"),
    ]
    for name, ev, prev in stage_map:
        if ev in by_name and prev in by_name:
            metrics[name] = round(by_name[ev]["t"] - by_name[prev]["t"], 3)
    sentence = str(by_name.get("first_sentence", {}).get("sentence") or "")
    if "[emotion:serious]" in sentence:
        metrics["serious_tagged"] = True
    return metrics


def werr(reference: str, hypothesis: str) -> float:
    ref_words = re.findall(r"\w+", (reference or "").lower())
    hyp_words = re.findall(r"\w+", (hypothesis or "").lower())
    if not ref_words:
        return 0.0
    prev = list(range(len(ref_words) + 1))
    for i, hw in enumerate(hyp_words, start=1):
        cur = [i] + [0] * len(ref_words)
        for j, rw in enumerate(ref_words, start=1):
            cost = 0 if hw == rw else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    dist = prev[-1]
    return round(dist / len(ref_words), 4)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("events", type=Path)
    ap.add_argument("--refs", type=Path, default=None, help="json mapping utterance_id -> expected text for STT WER")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    events = load_events(args.events)
    turns = split_turns(events)
    all_metrics = [turn_metrics(t) for t in turns]

    e2e = [m["e2e_s"] for m in all_metrics if "e2e_s" in m]
    out = {
        "turns": len(turns),
        "e2e_s": {
            "p50": round(statistics.median(e2e), 3) if e2e else None,
            "p95": round(sorted(e2e)[int(0.95 * (len(e2e) - 1))] if e2e else None, 3),
        },
        "stages": {},
        "serious_tagged_turns": sum(1 for m in all_metrics if m.get("serious_tagged")),
    }
    for name, budget in STAGE_BUDGETS.items():
        if name.startswith("e2e_"):
            continue
        vals = [m.get(name) for m in all_metrics if name in m]
        out["stages"][name] = {
            "p50": round(statistics.median(vals), 3) if vals else None,
            "budget_s": budget,
            "pass": bool(vals and statistics.median(vals) <= budget),
        }
    out["e2e_pass_p50"] = bool(out["e2e_s"]["p50"] is not None and out["e2e_s"]["p50"] <= STAGE_BUDGETS["e2e_p50"])
    out["e2e_pass_p95"] = bool(out["e2e_s"]["p95"] is not None and out["e2e_s"]["p95"] <= STAGE_BUDGETS["e2e_p95"])

    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(f"turns scored: {len(turns)}")
        print(f"e2e p50: {out['e2e_s']['p50']}s (pass <= {STAGE_BUDGETS['e2e_p50']}s)")
        print(f"e2e p95: {out['e2e_s']['p95']}s (pass <= {STAGE_BUDGETS['e2e_p95']}s)")
        for name, info in out["stages"].items():
            print(f"  {name}: p50={info['p50']}s pass={info['pass']} (budget {info['budget_s']}s)")
        print(f"serious turns tagged serious: {out['serious_tagged_turns']}")

    if args.refs is not None:
        refs = json.loads(args.refs.read_text(encoding="utf-8"))
        turns = split_turns(events)
        wer_fail = 0
        n = 0
        for t in turns:
            stt = t["events"][-1]
            evs = t["events"]
            stt_ev = None
            sent_ev = None
            for e in evs:
                if e.get("event") == "stt_final":
                    stt_ev = e
                if e.get("event") == "first_sentence":
                    sent_ev = e
            uid = str(stt_ev.get("utterance_id") or sent_ev.get("utterance_id") or "")
            if uid not in refs:
                continue
            n += 1
            wer = werr(refs[uid], stt_ev.get("text") or "")
            if wer > 0.08:
                wer_fail += 1
        print(f"stt wer: n={n} failures_over_8pct={wer_fail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
