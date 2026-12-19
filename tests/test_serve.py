import json

import pytest

from dspine2_mlx import cli, loader, serve


def test_state_folder(tmp_path):
    for d in ("t", "d"):
        (tmp_path / d).mkdir()
    st = serve.prepare_state(str(tmp_path / "s"), "old", tmp_path / "t", tmp_path / "d")
    st = serve.prepare_state(str(tmp_path / "s"), "qwen", tmp_path / "t", tmp_path / "d")
    assert sorted(p.name for p in (st / "models").iterdir()) == ["drafter", "qwen"]
    cfg = json.loads((st / "model_settings.json").read_text())["models"]["qwen"]
    assert cfg == {"dflash_enabled": True, "dflash_draft_model": str(st / "models" / "drafter")}
    st = serve.prepare_state(str(tmp_path / "s"), "qwen", tmp_path / "t", None)
    assert [p.name for p in (st / "models").iterdir()] == ["qwen"]
    assert json.loads((st / "model_settings.json").read_text())["models"]["qwen"] == {}


@pytest.mark.parametrize("name", ["drafter", "a/b", ".x"])
def test_bad_names(tmp_path, name):
    with pytest.raises(ValueError):
        serve.prepare_state(str(tmp_path), name, tmp_path, None)


def test_defaults_are_local_and_measured():
    a = serve.parser().parse_args(["--target", "t"])
    assert (a.host, a.bits, a.draft_up_to, a.drafter) == ("127.0.0.1", 4, 1, loader.DRAFTER)
    c = cli.parser().parse_args(["--prompt", "x", "--target", "t"])
    assert (c.engine, c.draft_bits, c.min_conf, c.copy_rows) == ("omlx", 4, 0.4, 0)


def test_resolve(tmp_path):
    assert loader.resolve(str(tmp_path)) == tmp_path.resolve()
    with pytest.raises(FileNotFoundError):
        loader.resolve("no-such-folder")


GOOD = {"model_type": "qwen4_moe", "text_config": dict(loader.SHAPE)}


def test_any_qwen4_35b_build_is_accepted(tmp_path):
    for q in ({}, {"quantization": {"bits": 8, "group_size": 64}}, {"quantization": {"bits": 3, "group_size": 64}}):
        (tmp_path / "config.json").write_text(json.dumps({**GOOD, **q}))
        assert loader.resolve_target(str(tmp_path)) == tmp_path.resolve()


@pytest.mark.parametrize("key,value", [("model_type", "qwen3_5_moe_text"), ("num_hidden_layers", 48), ("hidden_size", 1024)])
def test_other_models_are_refused_before_download(tmp_path, monkeypatch, key, value):
    import huggingface_hub

    (tmp_path / "config.json").write_text(json.dumps({"text_config": {**loader.SHAPE, key: value}}))
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo, f: str(tmp_path / f))
    monkeypatch.setattr(loader, "resolve", lambda p: pytest.fail("downloaded"))
    with pytest.raises(ValueError, match=key):
        loader.resolve_target("org/other-model")


def test_target_must_be_chosen():
    with pytest.raises(SystemExit):
        serve.parser().parse_args([])
