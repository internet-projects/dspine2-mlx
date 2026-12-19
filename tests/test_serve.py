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
    a = serve.parser().parse_args([])
    assert (a.host, a.bits, a.draft_up_to, a.drafter) == ("127.0.0.1", 4, 1, loader.DRAFTER)
    c = cli.parser().parse_args(["--prompt", "x"])
    assert (c.engine, c.draft_bits, c.min_conf, c.copy_rows) == ("omlx", 4, 0.4, 0)


def test_resolve(tmp_path):
    assert loader.resolve(str(tmp_path)) == tmp_path.resolve()
    with pytest.raises(FileNotFoundError):
        loader.resolve("no-such-folder")
