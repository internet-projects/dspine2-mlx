"""Find the models and load a target + DSpine2 drafter pair.

oMLX's Qwen4 patch has to run before anything imports ``mlx_vlm.models.qwen4_exp``, and ``.target``
does. So ``.target`` and ``.generate`` are imported inside :func:`load_pair`, never at the top.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

TARGET = "netprojects/Qwen4-35B-A3B-LayerFit-MLX-4bit"
DRAFTER = "netprojects/Qwen4-35B-A3B-DSpine2-b8-MLX"


def resolve(path: str) -> Path:
    """A local folder, a Hugging Face id, or ``org/name/subfolder``."""
    local = Path(path).expanduser()
    if local.is_dir():
        return local.resolve()
    parts = str(path).split("/")
    if len(parts) not in (2, 3) or not all(parts):
        raise FileNotFoundError(f"{path} is neither a folder nor a Hugging Face model id")
    from huggingface_hub import snapshot_download

    if len(parts) == 3:
        return Path(snapshot_download("/".join(parts[:2]), allow_patterns=[f"{parts[2]}/*"])) / parts[2]
    # the files of the repo itself, not of its subfolders
    return Path(snapshot_download(path, ignore_patterns=["*/*.safetensors"]))


def load_pair(target: str, drafter: str, *, engine: str = "omlx", bits: int = 4, kernels: bool = True) -> SimpleNamespace:
    """Load both models. ``engine`` is ``omlx`` (fast) or ``stock`` (mlx-vlm 0.8.5 or newer with Qwen4)."""
    if engine == "omlx":
        if "mlx_vlm.models.qwen4_exp.language" in sys.modules and "dspine2_mlx.omlx_target" not in sys.modules:
            raise RuntimeError("mlx_vlm's qwen4_exp was imported before oMLX's patch; load the pair first")
        from omlx.patches.mlx_vlm_qwen4_exp_compat import apply_mlx_vlm_qwen4_exp_compat_patch

        if not apply_mlx_vlm_qwen4_exp_compat_patch():
            raise RuntimeError("oMLX's Qwen4 patch did not apply; dspine2-mlx is pinned to oMLX 0.8.7")
        from .omlx_target import OmlxQwen4Target, apply_omlx_model_kernels, apply_omlx_patches

        apply_omlx_patches()
    import json

    from mlx_vlm import load

    from .drafter import DSpine2Config, DSpine2Drafter
    from .target import Qwen4Target

    tpath, dpath = resolve(target), resolve(drafter)
    model, processor = load(str(tpath))
    lm = model.language_model
    patches = apply_omlx_model_kernels(model) if engine == "omlx" and kernels else None
    cfg = DSpine2Config.from_dict(json.loads((dpath / "config.json").read_text()))
    tgt = OmlxQwen4Target(lm, cfg, arm_kernels=kernels) if engine == "omlx" else Qwen4Target(lm, cfg)
    d = DSpine2Drafter.from_pretrained(dpath, tgt.embed, tgt.lm_head)
    if bits:
        d.quantize(bits)                    # nothing left to do for an already quantized file
    tok = getattr(processor, "tokenizer", processor)
    eos = set()
    for e in (getattr(lm.args, "eos_token_id", None), getattr(tok, "eos_token_id", None)):
        eos.update([e] if isinstance(e, int) else [int(x) for x in e] if isinstance(e, (list, tuple)) else [])
    return SimpleNamespace(model=model, processor=processor, tokenizer=tok, target=tgt, drafter=d, eos=eos,
                           patches=patches, target_path=tpath, drafter_path=dpath)


def encode_chat(tokenizer, text: str, thinking: bool) -> list:
    s = tokenizer.apply_chat_template([{"role": "user", "content": text}], enable_thinking=thinking, tokenize=False,
                                      add_generation_prompt=True)
    return tokenizer.encode(s, add_special_tokens=False)
