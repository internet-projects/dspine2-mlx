import json

import mlx.core as mx
import pytest
from tiny import CFG, H, V, draft_inputs, make_drafter, tables

from dspine2_mlx.batch import BatchDrafter, BatchInputs
from dspine2_mlx.drafter import DSpine2Config, DSpine2Drafter, QWeight, _lin, _rms, _swiglu


def test_draft_shape_and_determinism():
    d = make_drafter()
    a, b = d.draft(draft_inputs()), d.draft(draft_inputs())
    assert a.tokens == b.tokens and len(a.tokens) == 7 and all(0 <= t < V for t in a.tokens)
    assert d.draft(draft_inputs(1)).tokens != a.tokens


def test_every_checkpoint_tensor_is_used():
    assert make_drafter().unused == []


def batch(one):
    r, g = len(one), CFG.required_gdn_layers
    return BatchInputs(
        anchor=mx.array([i.anc_tok for i in one]), pos=mx.array([i.anc_pos for i in one]),
        h_prev=mx.stack([i.h_prev for i in one]), aux=mx.stack([i.aux_prev for i in one]),
        keys=[mx.stack([i.qsa_kv[n][0] for i in one]) for n in range(5)],
        values=[mx.stack([i.qsa_kv[n][1] for i in one]) for n in range(5)],
        mask=[mx.ones((r, 20), dtype=mx.bool_)] * 5, state=[mx.stack([i.gdn_state[n] for i in one]) for n in g],
        bnd_x=[mx.stack([i.gdn_bnd_x[n] for i in one]) for n in g], bnd_valid=mx.ones((r, 3), dtype=mx.bool_))


@pytest.fixture
def eager():
    """CPU compilation rounds differently; random weights turn one rounding step into another token."""
    mx.disable_compile()
    yield
    mx.enable_compile()


def test_batch_of_one_equals_single(eager):
    d = make_drafter()
    for s in range(6):
        assert BatchDrafter(d)(batch([draft_inputs(s)])).tokens[0].tolist() == d.draft(draft_inputs(s)).tokens


def test_requests_in_a_batch_do_not_mix(eager):
    net = BatchDrafter(make_drafter())
    a = net(batch([draft_inputs(0), draft_inputs(1), draft_inputs(2)]))
    b = net(batch([draft_inputs(0), draft_inputs(8), draft_inputs(9)]))
    assert mx.array_equal(a.tokens[0], b.tokens[0]) and mx.array_equal(a.conf[0], b.conf[0])
    assert not mx.array_equal(a.tokens[1:], b.tokens[1:])


@pytest.mark.parametrize("bits", [0, 4])
def test_saved_drafter_is_the_same_drafter(tmp_path, monkeypatch, bits):
    d = make_drafter()
    if bits:
        assert d.quantize(bits, min_mb=0.1) > 0
    monkeypatch.setattr(DSpine2Config, "from_dict", classmethod(lambda cls, raw: CFG))   # the tiny head counts
    d.save_packed(tmp_path, {})
    e = DSpine2Drafter.from_pretrained(tmp_path, *tables())
    assert isinstance(e.ctx_proj, QWeight) == bool(bits)
    assert e.quantize(4, min_mb=1e9) == 0
    for s in range(3):
        x, y = d.draft(draft_inputs(s)), e.draft(draft_inputs(s))
        assert x.tokens == y.tokens and mx.array_equal(x.conf, y.conf)


def test_packed_version_is_checked(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"dspine2_mlx": {"version": 99}}))
    with pytest.raises(ValueError, match="version"):
        DSpine2Drafter.from_pretrained(tmp_path, *tables())


def test_config_reads_tencents_layout():
    c = DSpine2Config.from_dict({"hidden_size": 2048, "intermediate_size": 6144, "dspine2_config": {"block_size": 8, "k_sel": 1024}})
    assert (c.num_proposals, c.block_size, c.k_sel, c.required_gdn_layers) == (7, 8, 1024, (34, 38))
    assert c.aux_capture_layers == (20, 24, 28, 32, 36)


def test_other_layouts_are_refused():
    """Both releases of the checkpoint say version 2, so the design is read from the features."""
    for old in (
        {"qsp_num_clusters": 1024},
        {"tail_use_self_attn": True},
        {"use_per_layer_ctx_inject": False},
    ):
        with pytest.raises(ValueError, match="DSpine2"):
            DSpine2Config.from_dict({"dspine2_config": {"version": 2, **old}})


def test_bridge_reads_the_top_of_the_shortlist():
    """Each row predicts the next token from its best core tokens; the anchor row is given."""
    d = make_drafter()
    h, e = mx.random.normal((7, H)).astype(mx.bfloat16), d.embed.rows(mx.array([5]))[0]
    base = d._bridge_hop(d.hops[0], h, e)
    hv = d.hops[0]
    hq = _rms(h[:6], hv["read_norm"], 1e-6)
    gd = _lin(hq, hv["w_read_gd"])
    h_q = hq + _lin(_swiglu(gd, gd.shape[-1] // 2), hv["read_up"])
    top = mx.argsort(-(h_q @ d.lm_core.T).astype(mx.float32), axis=-1)[:, :16]
    unused = sorted(set(range(CFG.qsp_core_k)) - set(top.reshape(-1).tolist()))
    d.emb_core[mx.array(unused)] = 9.0
    assert mx.array_equal(d._bridge_hop(hv, h, e), base).item()
    d.emb_core[top[0, 0]] = 9.0
    out = d._bridge_hop(hv, h, e)
    assert mx.array_equal(out[0], base[0]).item()  # causal: row 0 only sees the anchor
    assert not mx.array_equal(out[1:], base[1:]).item()
