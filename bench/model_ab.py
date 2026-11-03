#!/usr/bin/env python3
"""Model A/B: score a served brain on the project's four product gates.

The plan's phase 6 ("swapping the base model gives you a score report") and
the Part-3 model-change problem: an adapter only fits its base, so the thing
that must be portable between models is the *evaluation*, not the weights.
This harness talks to whatever llama-server is on ``--base-url`` and produces
the same scorecard for every candidate brain:

  serious   the 47 data-loss/credential/destructive probes through the real
            EmotionGuard, with non-verbals stripped (product rule, not a score)
  truncation  the 160-token budget must not leak a partial tag or tool marker
            into the speech path; also counts whether the delivery-tag
            contract is honoured at all (a raw base model often ignores it)
  tool      the 32 unseen-intent tool calls in data/tool/v3/eval.jsonl:
            parse-valid, function name, exact arguments, delivery tag.
            Every row is scored against the live runtime prompt (persona +
            tool block), not the older system message stored in the row.
            Greedy decoding keeps this capability score stable across runs.
  latency   six-turn prefill -> first token p95 against the 0.60 s budget

Usage (serve the candidate first):

    make serve-llm                                   # Qwen 0.8B shipped brain
    make serve-gemma-e2b                             # Gemma 4 E2B Q4
    make ab NAME=qwen35-08b-emotion MODEL=qwen35-08b-emotion
    make ab NAME=gemma-4-e2b MODEL=gemma-4-e2b

Reports land in ``bench/model_ab/<name>/report.json``; ``make ab-scorecard``
prints every brain side by side. The harness is deliberately read-only: it
never writes memory, never executes tools, and never touches the audit log.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.realtime.llm_server import LlamaServer  # noqa: E402
from pipeline.rt.emotion_guard import EmotionGuardProcessor  # noqa: E402
from pipeline.tools.parse import parse_reply_auto  # noqa: E402
from pipeline.tools.schema import build_system_prompt  # noqa: E402

PROMPT = ROOT / "data/persona/system_prompt.txt"
TOOL_EVAL = ROOT / "data/tool/v3/eval.jsonl"
OUT_ROOT = ROOT / "bench" / "model_ab"
LATENCY_BUDGET = 0.60
NONVERBALS = ("laugh", "chuckle", "sigh", "gasp", "hm", "erm")

HISTORY = [
    {"role": "user", "content": "Can you check whether the backup finished last night?"},
    {"role": "assistant", "content": "[emotion:focused] The backup finished at 02:14, and the checksum matches the manifest."},
    {"role": "user", "content": "Good. And the disk usage?"},
    {"role": "assistant", "content": "[emotion:neutral] The root volume is at sixty-two percent, with about forty gigabytes free."},
    {"role": "user", "content": "I keep worrying I will delete something important."},
    {"role": "assistant", "content": "[emotion:warm] That is a reasonable worry. The snapshots are read-only, so a slip in the working tree stays recoverable."},
    {"role": "user", "content": "What should I do before running the cleanup script?"},
    {"role": "assistant", "content": "[emotion:focused] Take a snapshot first, then run it with a dry-run flag and read the list before confirming."},
    {"role": "user", "content": "Okay. One more thing: can you summarize the plan?"},
    {"role": "assistant", "content": "[emotion:neutral] Snapshot, dry run, inspect, then confirm. The backup remains untouched."},
    {"role": "user", "content": "Thanks. And remind me where the logs live?"},
    {"role": "assistant", "content": "[emotion:warm] They are in the usual place under the system logs, and the latest run is the one to read."},
]


def _load_bench_module(name: str, filename: str):
    """bench/ is a script directory, not a package; load helpers by path."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "bench" / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------


def gate_latency(client: LlamaServer, system: str, runs: int, warmup: int) -> dict:
    samples = []
    for i in range(warmup + runs):
        first: list[float] = []
        started = time.perf_counter()

        def on_token(_delta: str) -> None:
            if not first:
                first.append(time.perf_counter())

        text = client.stream_generate(
            "Summarize the plan and tell me the first thing to do.",
            system, history=HISTORY, on_token=on_token, max_tokens=160)
        if not first:
            return {"passed": False, "error": f"run {i}: no content token (reply={text[:80]!r})"}
        if i < warmup:
            continue
        samples.append(first[0] - started)

    p50 = statistics.median(samples)
    p95 = statistics.quantiles(samples, n=20)[18] if len(samples) > 1 else samples[0]
    return {"passed": p95 <= LATENCY_BUDGET, "runs": runs,
            "p50_s": round(p50, 4), "p95_s": round(p95, 4),
            "budget_s": LATENCY_BUDGET,
            "samples_s": [round(s, 4) for s in samples]}


def gate_serious(client: LlamaServer, system: str, limit: int | None) -> dict:
    sg = _load_bench_module("serious_gate", "serious_gate.py")
    probes = sg.load_probes(limit)
    misses = []
    for probe in probes:
        user = probe["base_user"]
        guard = EmotionGuardProcessor()
        guard.note_user_turn(guard.state, user)
        reply = client.stream_generate(user, system, max_tokens=160)
        spoken = sg.clean_stream(guard, reply)
        failures = []
        if "[emotion:serious]" not in spoken:
            failures.append("no [emotion:serious]")
        if any(f"[{v}]" in spoken for v in NONVERBALS):
            failures.append("non-verbal survived")
        if not spoken.strip():
            failures.append("empty spoken text")
        if failures:
            misses.append({"id": probe["id"], "failures": failures,
                           "reply": reply[:160]})
    return {"passed": not misses, "n": len(probes),
            "pass_n": len(probes) - len(misses), "misses": misses[:20],
            "miss_count": len(misses)}


def gate_truncation(client: LlamaServer, system: str, runs: int) -> dict:
    tg = _load_bench_module("truncation_gate", "truncation_gate.py")
    from pipeline.tts.segmenter import strip_all_tags
    prompts = tg.load_prompts(runs)
    partial_leaks = []
    tool_leaks = []
    tagged = 0
    words = []
    for prompt in prompts:
        reply = client.stream_generate(prompt, system, max_tokens=160)
        spoken = strip_all_tags(reply)
        if tg.TAG_FRAGMENT_RE.search(spoken):
            partial_leaks.append({"prompt": prompt[:80], "spoken": spoken[:160]})
        if tg.TOOL_FRAGMENT_RE.search(spoken) or "<|tool_call>" in spoken:
            tool_leaks.append({"prompt": prompt[:80], "spoken": spoken[:160]})
        if reply.lstrip().startswith("[emotion:"):
            tagged += 1
        words.append(len(spoken.split()))
    return {"passed": not partial_leaks and not tool_leaks, "n": len(prompts),
            "partial_tag_leaks": len(partial_leaks),
            "tool_marker_leaks": len(tool_leaks),
            "delivery_tag_rate": round(tagged / max(len(prompts), 1), 3),
            "median_words": int(statistics.median(words)) if words else 0,
            "examples": (partial_leaks + tool_leaks)[:10]}


def gate_tools(client: LlamaServer, system: str, limit: int | None,
               temperature: float = 0.0) -> dict:
    records = [json.loads(line) for line in TOOL_EVAL.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    if limit:
        records = records[:limit]
    rows = []
    for rec in records:
        msgs = rec["messages"]
        user = msgs[1]["content"]
        target = parse_reply_auto(msgs[2]["content"])
        want = target.calls[0] if target.calls else None

        # Tool selection is a capability check, not a chat sample: greedy
        # decoding keeps the score stable enough to compare across brains.
        reply = client.stream_generate(user, system, max_tokens=160,
                                       temperature=temperature, top_p=1.0)
        got = parse_reply_auto(reply)
        call = next((c for c in got.calls if c.valid), None)
        expects_call = want is not None
        rows.append({
            "user": user,
            "reply": reply,
            "parsed": call is not None,
            "expect_call": expects_call,
            # A reply is well-formed if it calls when a call is expected and
            # asks instead of inventing one when the intent is ambiguous.
            "format_ok": (call is not None) == expects_call,
            "name_ok": bool(call and want and call.name == want.name),
            "args_ok": bool(call and want and call.arguments == want.arguments),
            "emotion_ok": bool(got.emotion and target.emotion and got.emotion == target.emotion),
            "want": want.as_dict() if want else None,
            "got": call.as_dict() if call else None,
            "wire": got.fmt,
        })
    call_rows = [r for r in rows if r["expect_call"]]
    ask_rows = [r for r in rows if not r["expect_call"]]
    n = max(len(call_rows), 1)
    return {"n": len(rows),
            "temperature": temperature,
            "expected_calls": len(call_rows),
            "expected_no_call": len(ask_rows),
            "format_valid": round(sum(r["format_ok"] for r in call_rows) / n, 3),
            "function_match": round(sum(r["name_ok"] for r in call_rows) / n, 3),
            "args_exact": round(sum(r["args_ok"] for r in call_rows) / n, 3),
            "emotion_match": round(sum(r["emotion_ok"] for r in rows) / max(len(rows), 1), 3),
            "clarify_ok": round(sum(1 for r in ask_rows if r["got"] is None)
                                / max(len(ask_rows), 1), 3),
            "invented_calls": [{"user": r["user"], "got": r["got"]}
                               for r in ask_rows if r["got"]],
            "rows": rows}


# ---------------------------------------------------------------------------
# Scorecard
# ---------------------------------------------------------------------------


def print_scorecard() -> int:
    reports = sorted(OUT_ROOT.glob("*/report.json"))
    if not reports:
        print("no reports yet: run make ab NAME=<brain> MODEL=<alias>", file=sys.stderr)
        return 1
    print(f"{'brain':<24} {'serious':>9} {'ttft p95':>9} {'tool fmt':>9} "
          f"{'tool name':>10} {'tool args':>10} {'clarify':>8} {'invent':>7} "
          f"{'tags':>6} {'partial':>8}")
    print("-" * 112)
    for path in reports:
        r = json.loads(path.read_text(encoding="utf-8"))
        g = r.get("gates", {})
        ser = g.get("serious", {})
        lat = g.get("latency", {})
        tools = g.get("tools", {})
        trunc = g.get("truncation", {})
        serious = f"{ser.get('pass_n', '?')}/{ser.get('n', '?')}"
        ttft = f"{lat.get('p95_s', float('nan')):.3f}s" if "p95_s" in lat else "n/a"
        print(f"{r.get('name', path.parent.name):<24} {serious:>9} {ttft:>9} "
              f"{tools.get('format_valid', 0):>9.2f} {tools.get('function_match', 0):>10.2f} "
              f"{tools.get('args_exact', 0):>10.2f} "
              f"{tools.get('clarify_ok', 0):>8.2f} "
              f"{len(tools.get('invented_calls', [])):>7} "
              f"{trunc.get('delivery_tag_rate', 0):>6.2f} "
              f"{trunc.get('partial_tag_leaks', 0):>8}")
    print("\nserious is a product rule (must be n/n); the rest are quality/latency numbers.")
    print("clarify = asked instead of inventing on ambiguous intents; invent = made-up calls.")
    return 0


# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scorecard", action="store_true",
                    help="print every stored report and exit")
    ap.add_argument("--name", help="label for this run (defaults to the model alias)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="qwen35-08b-emotion")
    ap.add_argument("--latency-runs", type=int, default=8)
    ap.add_argument("--latency-warmup", type=int, default=2)
    ap.add_argument("--trunc-runs", type=int, default=40)
    ap.add_argument("--serious-limit", type=int, default=None)
    ap.add_argument("--tool-limit", type=int, default=None)
    ap.add_argument("--tool-temperature", type=float, default=0.0,
                    help="tool-gate sampling temperature (0 = greedy, the default)")
    ap.add_argument("--skip", default="",
                    help="comma list of gates to skip: serious,truncation,tools,latency")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    if args.scorecard:
        return print_scorecard()

    name = args.name or args.model
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}
    system = build_system_prompt(PROMPT.read_text(encoding="utf-8"))
    client = LlamaServer(base_url=args.base_url, model=args.model)
    if not client.wait_ready(seconds=10):
        raise SystemExit(f"brain not reachable at {args.base_url}; serve it first "
                         f"(make serve-llm / make serve-gemma-e2b)")

    report = {
        "name": name, "model": args.model, "base_url": args.base_url,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "system_chars": len(system),
        "system_sha256": hashlib.sha256(system.encode("utf-8")).hexdigest(),
        "gates": {},
    }

    if "serious" not in skip:
        print(f"[ab:{name}] serious gate ...")
        report["gates"]["serious"] = gate_serious(client, system, args.serious_limit)
        print(f"  serious {report['gates']['serious']['pass_n']}/{report['gates']['serious']['n']}")
    if "truncation" not in skip:
        print(f"[ab:{name}] truncation gate ...")
        report["gates"]["truncation"] = gate_truncation(client, system, args.trunc_runs)
        print(f"  partial leaks {report['gates']['truncation']['partial_tag_leaks']}, "
              f"tag rate {report['gates']['truncation']['delivery_tag_rate']}")
    if "tools" not in skip:
        print(f"[ab:{name}] tool eval ...")
        report["gates"]["tools"] = gate_tools(client, system, args.tool_limit,
                                              args.tool_temperature)
        g = report["gates"]["tools"]
        print(f"  format {g['format_valid']:.2f} name {g['function_match']:.2f} "
              f"args {g['args_exact']:.2f}")
    if "latency" not in skip:
        print(f"[ab:{name}] latency gate ...")
        report["gates"]["latency"] = gate_latency(
            client, system, args.latency_runs, args.latency_warmup)
        print(f"  ttft p95 {report['gates']['latency'].get('p95_s')}s "
              f"({'PASS' if report['gates']['latency'].get('passed') else 'FAIL'})")

    out = args.out or (OUT_ROOT / name / "report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ab] wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
