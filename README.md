# DSpine2 for Qwen4-35B-A3B on Apple Silicon (MLX)

Lossless speculative decoding on Mac with Tencent's DSpine2 drafter: up to 2.1x faster than standard decoding, with identical greedy output.

DSpine2 proposes 7 tokens at a time and Qwen4 checks them all in one pass.

Version 0.2 runs the drafter Tencent released on 25 December 2026, which has a new, lighter design. Tencent reports 4.24 tokens per check for it on average, against 3.05 for DFlash2 ([model card](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8)).

DSpine2 on MLX is also part of Tencent's own repository since 26 December 2026 ([PR #30](https://github.com/Tencent/DSpine/pull/30), [MLX guide](https://github.com/Tencent/DSpine/blob/main/dspine_mlx/README.md)). This package adds an OpenAI-compatible server.

Drafter weights: [netprojects/Qwen4-35B-A3B-DSpine2-b8-MLX](https://huggingface.co/netprojects/Qwen4-35B-A3B-DSpine2-b8-MLX). License: Apache-2.0.

| One request, greedy | Plain Qwen4 | With DSpine2 | Speedup |
|---|---|---|---|
| Code edits (8 files, with prompt copy) | 135 tok/s | **279 tok/s** | **2.1x** |
| Math | 136 tok/s | **227 tok/s** | **1.7x** |
| Writing code | 136 tok/s | **209 tok/s** | **1.5x** |
| Answering a 26K-token prompt | 113 tok/s | **169 tok/s** | **1.5x** |
| Answering a 12K-token prompt | 115 tok/s | **165 tok/s** | **1.4x** |
| Average of 20 short prompts | 136 tok/s | **173 tok/s** | **1.3x** |

These speeds were measured with the first DSpine2 drafter (version 0.1). In a back-to-back run on the 20 short prompts, the new drafter was about 10% faster than the first one.

- **Same answers:** with the new drafter, greedy output was identical to plain decoding on 20 of 20 short prompts.
- **Faithful to Tencent's code:** drafts matched Tencent's reference implementation on 60 of 62 real cases. The other two differ only after the point where Qwen4 stops accepting the draft.

The table was measured on 18 and 19 December 2026 on a MacBook Pro M5 Max (128 GB) with the [LayerFit 4-bit Qwen4 build](https://huggingface.co/netprojects/Qwen4-35B-A3B-LayerFit-MLX-4bit), a 4-bit drafter, thinking off, oMLX 0.8.7 built from source without its optional compiled kernels, and mlx 0.32.5. The gains are largest on code, math, tool calls and long prompts. Open-ended chat and short rewrites run a little below plain speed (129 and 109 tok/s), and DFlash2 engines are faster on short chat prompts today.

## Quick start

```bash
python3.12 -m venv dspine2 && source dspine2/bin/activate
pip install "dspine2-mlx @ git+https://github.com/internet-projects/dspine2-mlx.git@v0.2.1"
dspine2-serve --target mlx-community/Qwen4-35B-A3B-4bit
```

**Works with any standard MLX build of [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B).** `--target` takes a Hugging Face id or a folder on your Mac, in bf16 or any MLX bit width that oMLX 0.8.7 loads. The measurements above use [netprojects/Qwen4-35B-A3B-LayerFit-MLX-4bit](https://huggingface.co/netprojects/Qwen4-35B-A3B-LayerFit-MLX-4bit).

You need an Apple Silicon Mac with macOS 15 or newer and Python 3.11, 3.12 or 3.13. This installs oMLX 0.8.7 from its official release, downloads the models on first use, and serves an OpenAI-compatible API at `http://127.0.0.1:8811/v1` (model name `qwen4-dspine2`).

One answer from the command line, compared with plain decoding:

```bash
dspine2-generate --target mlx-community/Qwen4-35B-A3B-4bit \
  --prompt "Write a merge sort in Python." --baseline
```

For code edits, add `--copy-rows 7`. When the answer repeats text from the prompt, that text is proposed directly:

```bash
dspine2-generate --target mlx-community/Qwen4-35B-A3B-4bit \
  --prompt @edit-request.txt --copy-rows 7 --baseline
```

## How it works

DSpine2 reads Qwen4's own memory instead of keeping a copy: the attention keys and values of five layers, the recurrent state of two linear-attention layers, and a few hidden states. From these it drafts a block of 7 tokens. Qwen4 checks the block in one pass, keeps the part it agrees with and adds one token of its own, so every check yields 1 to 8 tokens.

On the Mac:

- **Exact output.** The check runs in a row-exact mode that repeats the arithmetic of one-token decoding. Sampled output uses rejection sampling, which keeps Qwen4's own distribution.
- **Confidence control.** `--min-conf 0.4` checks only the drafts the drafter is sure enough about. This is the setting in the table above.
- **Long prompts.** The 2,048 context rows the drafter reads are chosen on the GPU with no wait for the CPU.
- **Several requests.** The server runs up to 8 requests together. A request on its own is drafted; requests that run together share each pass and decode plainly, which is faster for a group.

## Upgrading from version 0.1

Both drafters have the same name, but their designs differ, so each needs its own version of this package. Version 0.2 downloads the new drafter by itself. To stay on version 0.1, download the first drafter with `hf download netprojects/Qwen4-35B-A3B-DSpine2-b8-MLX --revision v0.1 --local-dir dspine2-v0.1` and pass `--drafter dspine2-v0.1`.

## Options

| `dspine2-serve` | |
|---|---|
| `--port 8811`, `--host 127.0.0.1` | address |
| `--parallel 8` | requests decoded together |
| `--target` | your Qwen4-35B-A3B MLX build: a Hugging Face id or a folder (required) |
| `--drafter` | the DSpine2 drafter; defaults to the NetProjects copy on Hugging Face |
| `--bits 4` | drafter precision: 4, 8 or 0 for bf16 |
| `--plain` | no drafting, to compare |

| `dspine2-generate` | |
|---|---|
| `--max-tokens`, `--temperature`, `--top-p`, `--top-k`, `--min-p` | generation settings |
| `--thinking` | let Qwen4 think first |
| `--copy-rows 7` | copy repeated text from the prompt |
| `--baseline` | time plain decoding too and compare the tokens |

## Repeat the measurements

```bash
git clone https://github.com/internet-projects/dspine2-mlx && cd dspine2-mlx
pip install -e ".[test]"
pytest                                                                  # CPU only, no downloads
python scripts/qwen4_dspine2_bench.py --target mlx-community/Qwen4-35B-A3B-4bit --fast --min-conf 0.4 --lossless 20  # the 20 short prompts
```

`scripts/openai_tps.py` and `scripts/parallel_tps.py` measure any OpenAI-compatible server on the same prompts.

## Related work

- DSpine for Qwen3.8-27B on MLX: [dspine-hybrid-mlx](https://github.com/internet-projects/dspine-hybrid-mlx) and [netprojects/Qwen3.8-27B-DSpine-b16-MLX](https://huggingface.co/netprojects/Qwen3.8-27B-DSpine-b16-MLX).
- MLX support contributed upstream to Tencent/DSpine: [PR #3](https://github.com/Tencent/DSpine/pull/3), [PR #21](https://github.com/Tencent/DSpine/pull/21) and [PR #30](https://github.com/Tencent/DSpine/pull/30) (DSpine2 for Qwen4-35B-A3B).

## License and credits

Apache-2.0. DSpine2 and its weights are by Tencent ([DSpine](https://github.com/Tencent/DSpine), [model card](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8)), Apache-2.0. The fast engine and server run on [oMLX](https://github.com/jundot/omlx), Apache-2.0. See [NOTICE](NOTICE).

Built by Paris Michalas, [NetProjects](https://netprojects.com). Not affiliated with Tencent, Alibaba/Qwen or the oMLX project.
