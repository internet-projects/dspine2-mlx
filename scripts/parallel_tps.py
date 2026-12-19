#!/usr/bin/env python3
"""Throughput of an OpenAI-compatible server at 1, 2, 4, 8 simultaneous requests (stdlib only).

Keeps N requests running until all bench prompts are answered; reports total and per-request tok/s and
the answer texts, so runs can be compared with each other."""
import argparse
import concurrent.futures as cf
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen4_dspine2_bench import PROMPTS  # noqa: E402


def ask(a, text, n):
    body = dict(model=a.model, messages=[{"role": "user", "content": text}], max_tokens=n, temperature=a.temperature,
                stream=True, stream_options={"include_usage": True}, chat_template_kwargs={"enable_thinking": False})
    req = urllib.request.Request(a.base + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0, first, last, out, usage = time.perf_counter(), None, None, [], {}
    with urllib.request.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            ev = json.loads(line[5:])
            usage = ev.get("usage") or usage
            for c in ev.get("choices", []):
                d = c.get("delta", {})
                s = d.get("content") or d.get("reasoning_content")
                if s:
                    last = time.perf_counter()
                    first = first or last
                    out.append(s)
    k = usage.get("completion_tokens", len(out))
    return dict(tokens=k, text="".join(out), t0=t0, first=first, last=last, tps=(k - 1) / max(1e-6, (last or t0) - (first or t0)))


ap = argparse.ArgumentParser()
ap.add_argument("--base", default="http://127.0.0.1:8811/v1")
ap.add_argument("--model", default="qwen4-dspine2")
ap.add_argument("--levels", default="1,2,4,8")
ap.add_argument("--kinds", default="", help="only these prompt kinds, comma separated")
ap.add_argument("--prompt-file", default="", help="ask this one text instead of the bench prompts")
ap.add_argument("--repeat", type=int, default=1)
ap.add_argument("--max-tokens", type=int, default=256)
ap.add_argument("--temperature", type=float, default=0.0)
ap.add_argument("--out", required=True)
a = ap.parse_args()
P = [(i, k, p) for i, (k, p) in enumerate(PROMPTS) if not a.kinds or k in a.kinds.split(",")] * a.repeat
if a.prompt_file:
    P = [(0, "file", Path(a.prompt_file).read_text())] * a.repeat
res = {}
for _ in range(2):
    ask(a, PROMPTS[0][1], 64)
for n in map(int, a.levels.split(",")):
    with cf.ThreadPoolExecutor(n) as ex:
        if n > 1:                                        # compile this width first
            list(ex.map(lambda p: ask(a, p[2], 48), P[:n]))
        t = time.perf_counter()
        rows = list(ex.map(lambda p: dict(ask(a, p[2], a.max_tokens), i=p[0], kind=p[1]), P))
        wall = time.perf_counter() - t
    tot = sum(r["tokens"] for r in rows)
    kinds = {k: round(sum(r["tps"] for r in rows if r["kind"] == k) / sum(r["kind"] == k for r in rows)) for k in dict.fromkeys(r["kind"] for r in rows)}
    res[n] = dict(total_tps=tot / wall, user_tps=sum(r["tps"] for r in rows) / len(rows), wall_s=wall, tokens=tot, by_kind=kinds, rows=rows)
    base = {r["i"]: r["text"] for r in res[min(res)]["rows"]}
    same = sum(r["text"] == base[r["i"]] for r in rows)
    print(f"{n} at once: total {tot / wall:6.1f} tok/s, each {res[n]['user_tps']:6.1f} tok/s, same text as {min(res)} at once {same}/{len(rows)} {kinds}", flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
