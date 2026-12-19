"""``dspine2-serve``: oMLX's OpenAI-compatible server with DSpine2 drafting.

One request at a time is drafted. When several run together they share each target pass and decode
plainly, which is faster for a group (``--draft-up-to`` changes the group size that still drafts).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List


def parser() -> argparse.ArgumentParser:
    from .loader import DRAFTER, TARGET_HELP

    ap = argparse.ArgumentParser(prog="dspine2-serve", description=__doc__.splitlines()[0])
    ap.add_argument("--target", required=True, help=TARGET_HELP)
    ap.add_argument("--drafter", default=DRAFTER)
    ap.add_argument("--state", default="~/.cache/dspine2-mlx/server", help="folder for the server's settings and model links")
    ap.add_argument("--name", default="qwen4-dspine2", help="model name in the API")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8811)
    ap.add_argument("--parallel", type=int, default=8, help="requests decoded at the same time")
    ap.add_argument("--bits", type=int, default=4, choices=[0, 4, 8], help="drafter precision; 0 keeps bf16")
    ap.add_argument("--draft-up-to", type=int, default=1, help="groups with more requests decode plainly")
    ap.add_argument("--fixed", action="store_true", help="always check whole blocks (no depth control)")
    ap.add_argument("--no-sizer", action="store_true", help="do not shorten blocks by confidence")
    ap.add_argument("--plain", action="store_true", help="no drafting (baseline)")
    ap.add_argument("--dflash", action="store_true", help="the drafter is a stock DFlash2 model")
    ap.add_argument("--log-level", default="info")
    return ap


def prepare_state(state: str, name: str, target: Path, drafter: Path | None) -> Path:
    """Write oMLX's settings and link the models into its model folder."""
    if name == "drafter" or "/" in name or name.startswith("."):
        raise ValueError(f"--name {name!r} is not usable as a model name")
    st = Path(state).expanduser().resolve()
    models = st / "models"
    models.mkdir(parents=True, exist_ok=True)
    for p in models.iterdir():
        if p.is_symlink():                  # links of an earlier run, possibly under another name
            p.unlink()
    for n, src in ((name, target), ("drafter", drafter)):
        if src is not None:
            (models / n).symlink_to(Path(src).resolve())
    cfg = {} if drafter is None else {"dflash_enabled": True, "dflash_draft_model": str(models / "drafter")}
    (st / "model_settings.json").write_text(json.dumps({"version": 4, "models": {name: cfg}}))
    return st


def omlx_argv(a: argparse.Namespace, st: Path) -> List[str]:
    return ["omlx", "serve", "--base-path", str(st), "--model-dir", str(st / "models"), "--host", a.host,
            "--port", str(a.port), "--max-concurrent-requests", str(a.parallel), "--memory-guard", "safe",
            "--no-cache", "--no-hf-cache", "--headless", "--log-level", a.log_level]


def main() -> None:
    a = parser().parse_args()
    from .loader import resolve, resolve_target

    try:
        target = resolve_target(a.target)
    except (FileNotFoundError, ValueError) as e:
        parser().error(str(e))
    drafter = None if a.plain else resolve(a.drafter)
    st = prepare_state(a.state, a.name, target, drafter)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")      # everything is local from here
    if not (a.plain or a.dflash):
        from .omlx_engine import install

        install(bits=a.bits, adaptive=not a.fixed, sizer=not a.no_sizer, draft_up_to=a.draft_up_to)
    import omlx.cluster.worker_shim as shim
    from omlx.cli import main as omlx_main

    shim.ensure_cluster_python_shim = lambda *a, **k: None               # leaves an installed oMLX app's files alone
    sys.argv = omlx_argv(a, st)
    print(f"dspine2-serve: http://{a.host}:{a.port}/v1  model {a.name}", flush=True)
    omlx_main()


if __name__ == "__main__":
    main()
