#!/usr/bin/env python3
"""Speed and acceptance bench for Qwen4-35B-A3B with Tencent's DSpine2-b8 drafter.

  python scripts/qwen4_dspine2_bench.py --target mlx-community/Qwen4-35B-A3B-4bit --fast --min-conf 0.4 --lossless 20 --out results.json

Steps: load target and drafter; lossless check (greedy DSpine2 text ==
plain greedy text) on the first N prompts; then per prompt: plain tok/s, DSpine2 tok/s and
accepted tokens per check (greedy), plus a sampled pass at T=0.6 like Tencent's card.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import mlx.core as mx

from dspine2_mlx.loader import DRAFTER, TARGET_HELP, load_pair

PROMPTS = [
    ("code", "Write a Python function that returns the n-th Fibonacci number using memoization, with a docstring and two doctests."),
    ("code", "Implement a thread-safe LRU cache class in Python with get and put methods. Explain the design briefly."),
    ("code", "Write a bash script that finds the 10 largest files under the current directory and prints their sizes in MB."),
    ("code", "Convert this to TypeScript with types: function groupBy(xs, f) { return xs.reduce((m, x) => { (m[f(x)] ||= []).push(x); return m; }, {}); }"),
    ("code", "Write a SQL query that returns, for each customer, their three most recent orders, using window functions."),
    ("math", "Solve step by step: a train leaves at 9:40 at 72 km/h, a second train leaves the same station at 10:10 at 90 km/h on the same track. When does the second train catch up?"),
    ("math", "Prove that the sum of the first n odd numbers equals n squared."),
    ("math", "Find all real x such that x^2 - 5x + 6 = 0 and explain each step."),
    ("math", "What is the probability of getting at least one six in four rolls of a fair die? Show the working."),
    ("chat", "Give me five practical tips for sleeping better when travelling across time zones."),
    ("chat", "Explain to a 12-year-old how a refrigerator keeps food cold."),
    ("chat", "Write a short, friendly email to a colleague asking to move our Thursday meeting to Friday morning."),
    ("chat", "What are the main differences between a Roth IRA and a traditional IRA? Keep it brief."),
    ("chat", "Summarize the plot of Homer's Odyssey in about 150 words."),
    ("chat", "Write a haiku sequence (three haiku) about autumn in Athens."),
    ("chat", "List the pros and cons of remote work for a small software team."),
    ("edit", "Rewrite this paragraph in a formal tone: hey so the server went down again last night and nobody noticed till like 8am, we really gotta fix the alerts."),
    ("edit", "Translate to Greek: The flight to Athens was delayed by two hours because of strong winds."),
    ("extract", "Extract the names, dates and amounts as JSON: 'On 3 March 2026 Maria paid 120 EUR to Nikos; on 5 March Nikos paid 45 EUR back.'"),
    ("reason", "A farmer has 17 sheep. All but 9 run away. How many are left? Explain the trick in the question."),
]


def render(processor, text: str, thinking: bool) -> list:
    tok = getattr(processor, "tokenizer", processor)
    msgs = [{"role": "user", "content": text}]
    kw = dict(tokenize=False, add_generation_prompt=True)
    try:
        s = tok.apply_chat_template(msgs, enable_thinking=thinking, **kw)
    except TypeError:
        s = tok.apply_chat_template(msgs, **kw)
    return tok.encode(s, add_special_tokens=False) if hasattr(tok, "encode") else tok(s)["input_ids"]


def block_timing(target, drafter, processor, thinking, reps=20):
    """Median ms of one target check of 1/2/4/8 tokens (rolled back) and of one draft, at ~200 context."""
    ids = render(processor, PROMPTS[0][1], thinking)
    cache = target.make_cache()
    target.prefill(ids, cache)
    out = {}
    for n in (1, 2, 4, 8):
        times = []
        for _ in range(reps + 3):
            t = time.perf_counter()
            logits, txn = target.verify([1] * n, cache)
            mx.eval(logits)
            times.append((time.perf_counter() - t) * 1e3)
            target.commit(txn, 0)
        out[str(n)] = round(sorted(times[3:])[len(times[3:]) // 2], 2)
    times = []
    for _ in range(reps + 3):
        t = time.perf_counter()
        d = drafter.draft(target.draft_inputs(cache, 1))
        mx.eval(mx.array(d.tokens))
        times.append((time.perf_counter() - t) * 1e3)
    out["draft"] = round(sorted(times[3:])[len(times[3:]) // 2], 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, help=TARGET_HELP)
    ap.add_argument("--drafter", default=DRAFTER)
    ap.add_argument("--out", default="qwen4_dspine2_bench.json")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--lossless", type=int, default=4, help="prompts checked for exact greedy equality")
    ap.add_argument("--prompts", type=int, default=len(PROMPTS))
    ap.add_argument("--sampled", type=int, default=8, help="prompts also run at T=0.6 top_p 0.95")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--long", type=int, default=0, help="also one long-context run with this many prompt tokens")
    ap.add_argument("--cache-limit-gb", type=float, default=2.0)
    ap.add_argument("--memory-limit-gb", type=float, default=80.0)
    ap.add_argument("--engine", choices=["stock", "omlx"], default="omlx",
                    help="target forward: stock mlx-vlm or oMLX's vendored Qwen4 (needs omlx)")
    ap.add_argument("--no-kernels", action="store_true", help="with --engine omlx: leave verify kernels off")
    ap.add_argument("--block-timing", action="store_true", help="time 1/2/4/8-token target blocks first")
    ap.add_argument("--fast", action="store_true",
                    help="with --engine omlx: oMLX's model kernels, one round trip per round, look-ahead plain decoding")
    ap.add_argument("--draft-bits", type=int, default=4, help="quantize the drafter's large projections (4 or 8)")
    ap.add_argument("--min-conf", type=float, default=0.0, help="with --fast: check only drafts above this running confidence")
    ap.add_argument("--copy-rows", type=int, default=0,
                    help="with --fast: copy up to this many tokens from the context when they repeat (7 suits code edits)")
    ap.add_argument("--verify-kernels", choices=["exact", "fast"], default="exact")
    args = ap.parse_args()
    if args.fast and args.engine != "omlx":
        ap.error("--fast needs --engine omlx")

    mx.set_cache_limit(int(args.cache_limit_gb * 2**30))
    mx.set_memory_limit(int(args.memory_limit_gb * 2**30))
    t0 = time.perf_counter()
    p = load_pair(args.target, args.drafter, engine=args.engine, bits=args.draft_bits, kernels=not args.no_kernels)
    load_s = time.perf_counter() - t0
    import mlx_vlm

    from dspine2_mlx.generate import (GenStats, dspine2_generate, dspine2_generate_fast, plain_generate,
                                      plain_generate_fast)
    target, drafter, processor, eos = p.target, p.drafter, p.processor, p.eos
    print(f"engine={args.engine} target={type(target.lm).__module__}", flush=True)
    if args.engine == "omlx" and args.verify_kernels == "fast" and target._verify_qmm is not None:
        arm = target._verify_qmm
        target._verify_qmm = lambda flag, row_exact=False: arm(flag)
    gen_plain, gen_draft = plain_generate, dspine2_generate
    if args.fast:
        from functools import partial
        gen_plain, gen_draft = plain_generate_fast, partial(dspine2_generate_fast, min_conf=args.min_conf, copy_rows=args.copy_rows)
    res = dict(target=args.target, drafter=args.drafter, mlx=mx.__version__, mlx_vlm=mlx_vlm.__version__,
               machine=platform.platform(), load_s=load_s, max_new=args.max_new,
               thinking=args.thinking, eos=sorted(eos), lossless=[], runs=[], sampled=[])
    print(f"loaded in {load_s:.1f}s; peak {mx.get_peak_memory()/2**30:.1f} GB", flush=True)

    # warm-up (compiles kernels)
    ids = render(processor, "Hello!", args.thinking)
    gen_plain(target, ids, 8, eos=eos)
    gen_draft(target, drafter, ids, 16, eos=eos)
    res["engine"] = args.engine
    res["options"] = dict(fast=args.fast, draft_bits=args.draft_bits, min_conf=args.min_conf, copy_rows=args.copy_rows,
                          verify_kernels=args.verify_kernels, kernels=p.patches)
    if args.block_timing:
        res["block_ms"] = block_timing(target, drafter, processor, args.thinking)
        print("block ms", res["block_ms"], flush=True)

    prompts = PROMPTS[: args.prompts]
    for i, (kind, text) in enumerate(prompts):
        ids = render(processor, text, args.thinking)
        sp = GenStats()
        ref = gen_plain(target, ids, args.max_new, eos=eos, stats=sp)
        sd = GenStats()
        out = gen_draft(target, drafter, ids, args.max_new, eos=eos, stats=sd)
        same = out == ref
        if i < args.lossless:
            first_diff = next((j for j, (a, b) in enumerate(zip(out, ref)) if a != b), None)
            res["lossless"].append(dict(i=i, equal=same, first_diff=first_diff, n=len(ref)))
        row = dict(i=i, kind=kind, prompt_tokens=len(ids), out_tokens=len(out), equal=same,
                   plain_tps=sp.decode_tps, dspine2_tps=sd.decode_tps, speedup=sd.decode_tps / max(1e-9, sp.decode_tps),
                   accepted_per_check=sd.tokens_per_round, rounds=sd.rounds, draft_ms=1000 * sd.draft_s / max(1, sd.rounds),
                   round_ms=1000 * sd.decode_s / max(1, sd.rounds), hist=sd.accept_hist)
        res["runs"].append(row)
        print(f"[{i:2d} {kind:7s}] plain {sp.decode_tps:6.1f} tok/s  dspine2 {sd.decode_tps:6.1f} tok/s  "
              f"x{row['speedup']:.2f}  acc/check {sd.tokens_per_round:.2f}  draft {row['draft_ms']:.0f} ms  "
              f"round {row['round_ms']:.0f} ms  equal={same}", flush=True)
        if i < args.sampled:
            ss = GenStats()
            gen_draft(target, drafter, ids, args.max_new, eos=eos, stats=ss, temperature=0.6, top_p=0.95,
                             key=mx.random.key(i))
            res["sampled"].append(dict(i=i, kind=kind, accepted_per_check=ss.tokens_per_round, tps=ss.decode_tps))
            print(f"      sampled T=0.6: acc/check {ss.tokens_per_round:.2f}  {ss.decode_tps:.1f} tok/s", flush=True)
        Path(args.out).write_text(json.dumps(res, indent=1))

    if args.long:
        filler = " ".join(f"Item {k}: the value of field {k % 97} is {k * 7 % 1000}." for k in range(args.long // 12))
        ids = render(processor, filler + "\n\nList the first ten items again exactly as written.", args.thinking)
        sp, sd = GenStats(), GenStats()
        gen_plain(target, ids, 128, eos=eos, stats=sp)
        gen_draft(target, drafter, ids, 128, eos=eos, stats=sd)
        res["long"] = dict(prompt_tokens=len(ids), plain_tps=sp.decode_tps, dspine2_tps=sd.decode_tps,
                           accepted_per_check=sd.tokens_per_round, prefill_s=sp.prefill_s)
        print(f"[long {len(ids)} tok] plain {sp.decode_tps:.1f}  dspine2 {sd.decode_tps:.1f}  acc/check {sd.tokens_per_round:.2f}")

    runs = res["runs"]
    if runs:
        def avg(key, rows):
            return sum(r[key] for r in rows) / len(rows)
        res["summary"] = dict(
            plain_tps=avg("plain_tps", runs), dspine2_tps=avg("dspine2_tps", runs),
            accepted_per_check=avg("accepted_per_check", runs),
            by_kind={k: dict(acc=avg("accepted_per_check", [r for r in runs if r["kind"] == k]),
                             tps=avg("dspine2_tps", [r for r in runs if r["kind"] == k]),
                             plain=avg("plain_tps", [r for r in runs if r["kind"] == k]))
                     for k in sorted({r["kind"] for r in runs})},
            all_equal=all(r["equal"] for r in runs),
            sampled_acc=(sum(s["accepted_per_check"] for s in res["sampled"]) / len(res["sampled"])) if res["sampled"] else None,
            peak_gb=mx.get_peak_memory() / 2**30,
        )
        print(json.dumps(res["summary"], indent=1))
    Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
