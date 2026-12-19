#!/usr/bin/env python3
"""Measure decode tok/s of any OpenAI-compatible server on the DSpine2 bench prompts (stdlib only).

  python scripts/openai_tps.py --base http://127.0.0.1:8090/v1 --model NAME --label splash-dflash2 --out x.json

Streams each chat completion (greedy, max_tokens 256, thinking per --thinking) and records the
time from first to last content token. Counts tokens with the server's usage block when present,
else by stream chunks.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen4_dspine2_bench import PROMPTS  # noqa: E402


def run_one(base, model, text, max_tokens, thinking, temperature):
    body = {"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens,
            "temperature": temperature, "stream": True, "stream_options": {"include_usage": True}}
    if not thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = last = None
    chunks = 0
    usage = None
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                delta = ch.get("delta", {})
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    now = time.perf_counter()
                    first = first or now
                    last = now
                    chunks += 1
    n = (usage or {}).get("completion_tokens") or chunks
    dur = (last - first) if (first and last and last > first) else None
    return dict(tokens=n, chunks=chunks, ttft_s=(first - t0) if first else None,
                tps=((n - 1) / dur) if dur else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()
    run_one(args.base, args.model, "Hello!", 16, args.thinking, args.temperature)   # warm-up
    rows = []
    for i, (kind, text) in enumerate(PROMPTS[: args.prompts]):
        r = run_one(args.base, args.model, text, args.max_tokens, args.thinking, args.temperature)
        r.update(i=i, kind=kind)
        rows.append(r)
        print(f"[{i:2d} {kind:7s}] {r['tokens']} tok  {r['tps'] or 0:.1f} tok/s  ttft {r['ttft_s'] or 0:.2f}s", flush=True)
    ok = [r["tps"] for r in rows if r["tps"]]
    res = dict(label=args.label, model=args.model, rows=rows, mean_tps=sum(ok) / len(ok) if ok else None,
               by_kind={k: (lambda v: sum(v) / len(v) if v else None)([r["tps"] for r in rows if r["kind"] == k and r["tps"]])
                        for k in sorted({r["kind"] for r in rows})})
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({"label": args.label, "mean_tps": res["mean_tps"], "by_kind": res["by_kind"]}, indent=1))


if __name__ == "__main__":
    main()
