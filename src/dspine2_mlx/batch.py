"""One DSpine2 draft pass for several requests.

Same arithmetic as :meth:`.drafter.DSpine2Drafter._draft_graph` with a leading request axis: rows of
different requests never mix. Shapes: R requests, B = 7 proposals, H hidden. All inputs are arrays, so
the whole pass is one compiled graph with no CPU wait; K/V rows are padded and masked per request.
"""

from __future__ import annotations

import math
from typing import Dict, List, NamedTuple, Optional

import mlx.core as mx

from . import kernels as _mk
from .drafter import BF16, F32, DSpine2Drafter, _causal_mask, _l2n, _lin, _rms, _silu_f32, _swiglu


class BatchInputs(NamedTuple):
    anchor: mx.array          # [R] newest token of each request
    pos: mx.array             # [R] its position (= committed length)
    h_prev: mx.array          # [R, H]
    aux: mx.array             # [R, 5, H]
    keys: List[mx.array]      # per drafter layer [R, n_kv, N, hd]
    values: List[mx.array]
    mask: List[mx.array]      # per drafter layer [R, N] valid K/V rows
    state: List[mx.array]     # per GDN layer (sorted) [R, Hv, Dv, Dk]
    bnd_x: List[mx.array]     # per GDN layer [R, 3, H]
    bnd_valid: mx.array       # [R, 3]


class BatchDraft(NamedTuple):
    tokens: mx.array          # [R, 7]
    conf: mx.array            # [R, 7] probability of each proposed token
    cand_ids: Optional[mx.array] = None   # sampled: [R, 7, K]
    cand_logq: Optional[mx.array] = None


class BatchDrafter:
    """Runs a loaded :class:`DSpine2Drafter` for R requests at once."""

    def __init__(self, drafter: DSpine2Drafter):
        self.d = drafter
        self.gdn_layers = sorted({lp["gdn"]["target_lid"] for lp in drafter.layers if lp["gdn"] is not None})
        self._fn: Dict[bool, object] = {}

    def __call__(self, inp: BatchInputs, *, sampling: Optional[mx.array] = None,
                 key: Optional[mx.array] = None) -> BatchDraft:
        """``sampling`` [R, 4] = temperature, top_p, min_p, top_k per request (temperature 0: greedy)."""
        sampled = sampling is not None
        fn = self._fn.get(sampled)
        if fn is None:
            def core(inp, sampling, key):
                return tuple(x for x in self._graph(BatchInputs(*inp), sampling, key) if x is not None)
            fn = self._fn[sampled] = mx.compile(core)
        return BatchDraft(*fn(tuple(inp), sampling, key if sampled else None))

    # ---------------- pieces ([R, B, ...]) ----------------
    @staticmethod
    def _conv2(x, a0, a1, base):
        R, B, H = x.shape
        xb = x.reshape(R, B, 128, H // 128).astype(F32)
        prev = mx.concatenate([mx.zeros_like(xb[:, :1]), xb[:, :-1]], axis=1)
        b0, b1 = base[0].reshape(128, -1).astype(F32), base[1].reshape(128, -1).astype(F32)
        y = (b0 + a0[..., None].astype(F32)) * xb + (b1 + a1[..., None].astype(F32)) * prev
        return y.astype(BF16).reshape(R, B, H)

    def _conv_prep(self, hn, ak, base):
        return self._conv2(hn, ak[..., 0:128], ak[..., 128:256], base[0])

    def _conv_finish(self, sub, ak, base, res):
        return (res + self._conv2(sub, ak[..., 256:384], ak[..., 384:512], base[1])).astype(BF16)

    def _qk(self, x, norm_1p, scale_1p, cos, sin, eps):
        xf = x.astype(F32)                                                  # [R, B, nh, 256]
        xn = (xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps) * norm_1p).astype(BF16)
        half = cos.shape[-1]
        x1, x2 = xn[..., :half].astype(F32), xn[..., half:2 * half].astype(F32)
        c, s = cos[:, :, None], sin[:, :, None]
        out = mx.concatenate([(x1 * c - x2 * s).astype(BF16), (x2 * c + x1 * s).astype(BF16), xn[..., 2 * half:]], axis=-1)
        return out if scale_1p is None else (out * scale_1p.astype(BF16)).astype(BF16)

    def _qsa(self, lp, hn_conv, q_steer, kp, vp, mask, cos, sin):
        cfg = self.d.cfg
        R, B, _ = hn_conv.shape
        nq, nkv, hd, eps = cfg.qsa_num_heads, cfg.qsa_num_kv_heads, cfg.qsa_head_dim, cfg.rms_norm_eps
        g = nq // nkv
        hq = hkv = hn_conv
        if q_steer is not None:
            hq, hkv = (hn_conv + q_steer).astype(BF16), (hn_conv + 0.5 * q_steer).astype(BF16)
        qg = _lin(hq, lp["wq"]).reshape(R, B, nq, 2 * hd)
        gate = qg[..., hd:]
        q = self._qk(qg[..., :hd], lp["q_norm_1p"], lp["q_scale_1p"], cos, sin, eps)
        k_blk = self._qk(_lin(hkv, lp["wk"]).reshape(R, B, nkv, hd), lp["k_norm_1p"], None, cos, sin, eps)
        v_blk = _lin(hkv, lp["wv"]).reshape(R, B, nkv, hd)
        scale = 1.0 / math.sqrt(hd)
        qf = q.astype(F32).reshape(R, B, nkv, g, hd).transpose(0, 2, 3, 1, 4)              # [R, nkv, g, B, hd]
        kb = k_blk.astype(F32).transpose(0, 2, 1, 3)[:, :, None]                           # [R, nkv, 1, B, hd]
        vb = v_blk.astype(F32).transpose(0, 2, 1, 3)[:, :, None]
        s_blk = mx.where(_causal_mask(B), (qf @ kb.swapaxes(-1, -2)) * scale, -mx.inf)
        lse_blk = mx.logsumexp(s_blk, axis=-1)                                              # [R, nkv, g, B]
        o_blk = mx.exp(s_blk - lse_blk[..., None]) @ vb
        qb = (qf * scale).astype(BF16).astype(F32).reshape(R, nkv, g * B, hd)
        s_pre = qb @ kp.astype(BF16).astype(F32).swapaxes(-1, -2)                           # [R, nkv, gB, N]
        s_pre = mx.where(mask[:, None, None], s_pre, -mx.inf)
        lse_pre = mx.logsumexp(s_pre, axis=-1)
        p_pre = mx.exp(s_pre - lse_pre[..., None]).astype(BF16).astype(F32)
        o_pre = (p_pre @ vp.astype(BF16).astype(F32)).reshape(R, nkv, g, B, hd)
        lse_pre = lse_pre.reshape(R, nkv, g, B)
        lse_kv = mx.logaddexp(lse_pre, lse_blk)
        sink = lp["sink"].reshape(nkv, g)[..., None]
        lse_all = mx.logaddexp(lse_kv, sink)
        o = mx.exp(lse_blk - lse_all)[..., None] * o_blk + mx.exp(lse_pre - lse_all)[..., None] * o_pre
        o = o.transpose(0, 3, 1, 2, 4).reshape(R, B, nq, hd)
        ao = (o * mx.sigmoid(gate.astype(F32))).astype(BF16).reshape(R, B, nq * hd)
        p_sink = mx.sigmoid(sink - lse_kv).transpose(0, 3, 1, 2).reshape(R, B, nq)
        tanh_lse = mx.tanh(0.1 * lse_kv).transpose(0, 3, 1, 2).reshape(R, B, nq)
        return _lin(ao, lp["wo"]), mx.concatenate([p_sink, tanh_lse], axis=-1)

    @staticmethod
    def _conv4(cur, bnd, bnd_valid, w):
        bnd = mx.where(bnd_valid[..., None], bnd.astype(F32), 0.0)
        seq = mx.concatenate([bnd, cur.astype(F32)], axis=1)                # [R, 3 + B, C]
        B = cur.shape[1]
        return (w[:, 3] * seq[:, 3:] + w[:, 2] * seq[:, 2:2 + B] + w[:, 1] * seq[:, 1:1 + B] + w[:, 0] * seq[:, :B])

    def _gdn(self, g, hn_conv, q_steer, S, bx, bnd_valid):
        cfg = self.d.cfg
        R, B, _ = hn_conv.shape
        Hk, Hv, D = cfg.gdn_k_heads, cfg.gdn_v_heads, cfg.gdn_head_dim
        rep, kdim, vdim, scale = Hv // Hk, Hk * D, Hv * D, D ** -0.5
        hq = hn_conv if q_steer is None else (hn_conv + q_steer).astype(BF16)
        q_d = _lin(hq, g["wq"])
        z = _lin(hn_conv, g["wz"])
        Skv = S.astype(BF16).astype(F32).swapaxes(-1, -2)                   # [R, Hv, Dk, Dv]

        def heads(x):                                                       # [R, B, kdim] -> [R, Hv, B, D]
            return mx.repeat(_l2n(_silu_f32(x).reshape(R, B, Hk, D)), rep, axis=2).transpose(0, 2, 1, 3)

        if g["mode"] == "readonly":
            qh = heads(self._conv4(q_d, _lin(bx, g["wq"]), bnd_valid, g["conv_q"]))
            o = ((qh.astype(BF16).astype(F32) @ Skv) * scale).transpose(0, 2, 1, 3)
        else:
            a = _lin(hn_conv, g["wa"]).astype(F32)
            b = _lin(hn_conv, g["wb"]).astype(F32)
            cur = mx.concatenate([q_d, _lin(hn_conv, g["wkv"])], axis=-1)
            bnd = mx.concatenate([_lin(bx, g["wq"]), _lin(bx, g["wkv"])], axis=-1)
            c = self._conv4(cur, bnd, bnd_valid, mx.concatenate([g["conv_q"], g["conv_kv"]], axis=0))
            qh, kh = heads(c[..., :kdim]), heads(c[..., kdim:2 * kdim])
            vh = _silu_f32(c[..., 2 * kdim:]).reshape(R, B, Hv, D).transpose(0, 2, 1, 3)
            x_sp = a + g["dt_bias"]
            sp = mx.where(x_sp > 20.0, x_sp, mx.log1p(mx.exp(mx.minimum(x_sp, 20.0))))
            gh = (-mx.exp(g["A_log"]) * sp).swapaxes(-1, -2)                # [R, Hv, B]
            bh = mx.sigmoid(b).swapaxes(-1, -2)
            cg = mx.cumsum(gh, axis=-1)
            ar = mx.arange(B)
            pd = mx.where(ar[:, None] > ar[None, :], mx.exp(cg[..., :, None] - cg[..., None, :]), 0.0)
            eye = mx.eye(B, dtype=F32)
            L = (kh @ kh.swapaxes(-1, -2)) * bh[..., None] * pd
            L2 = L @ L
            inv = ((eye - L) @ (eye + L2)) @ (eye + L2 @ L2)
            r_q = qh.astype(BF16).astype(F32) @ Skv
            r_k = kh.astype(BF16).astype(F32) @ Skv
            ecg = mx.exp(cg)[..., None]
            delta = inv @ ((vh - r_k * ecg) * bh[..., None])
            intra = (((qh * scale) @ kh.swapaxes(-1, -2)) * (pd + eye)) @ delta
            o = (r_q * scale * ecg + intra).transpose(0, 2, 1, 3)
        inv_o = mx.rsqrt(mx.mean(o * o, axis=-1, keepdims=True) + cfg.rms_norm_eps)
        og = (o * inv_o * g["norm_w"] * mx.sigmoid(z.astype(F32).reshape(R, B, Hv, D))).astype(BF16)
        return _lin(og.reshape(R, B, vdim), g["out_proj"])

    def _hop(self, hv, h, raw_e, u_prev):
        d, cfg = self.d, self.d.cfg
        R, B, H = h.shape
        S, eps = B - 1, cfg.rms_norm_eps
        hq = _rms(h[:, :S], hv["read_norm"], eps).reshape(R * S, H)
        gd = _lin(hq, hv["w_read_gd"])
        h_q = (hq + _lin(_swiglu(gd, gd.shape[-1] // 2), hv["read_up"])).astype(BF16)
        logits_core = (h_q @ d.lm_core.T).astype(BF16).astype(F32)
        c_logits = (h_q @ hv["router"].T).astype(BF16).astype(F32)
        kt = cfg.qsp_top_clusters
        top_c = mx.argpartition(-c_logits, kth=kt - 1, axis=-1)[:, :kt]
        dyn_ids = d.cluster_token_ids[top_c].reshape(R * S, -1)
        dyn_nov = d.cluster_is_novel[top_c].reshape(R * S, -1)
        logits_dyn = mx.where(dyn_nov, d.lm_head.dot(dyn_ids, h_q), -1.0e9)
        p = mx.softmax(mx.concatenate([logits_core, logits_dyn], axis=-1) * hv["beta"], axis=-1)
        kc = logits_core.shape[-1]
        e_pred = (p[:, :kc].astype(BF16) @ d.emb_core).astype(BF16).astype(F32)
        e_pred = (e_pred + d.embed.mix(dyn_ids, p[:, kc:].astype(BF16), H)).astype(BF16).reshape(R, S, H)
        e_in = mx.concatenate([raw_e[:, None], e_pred], axis=1)
        en = _lin(_rms(e_in, hv["emb_norm"], eps), hv["w_en_all"]).astype(F32)
        hn = _lin(_rms(h, hv["state_norm"], eps), hv["w_hn_all"]).astype(F32)
        sd, nh = cfg.qsp_spine_dim, cfg.qsp_num_heads
        hd = sd // nh

        def heads(x):
            return x.reshape(R, B, nh, hd).transpose(0, 2, 1, 3)

        sc = (heads(hn[..., :sd]) @ heads(en[..., :sd]).swapaxes(-1, -2)) * (hd ** -0.5) + d.qsp_alibi
        sc = mx.where(_causal_mask(B), sc, -mx.inf)
        agg = (mx.softmax(sc, axis=-1) @ heads(en[..., sd:2 * sd])).transpose(0, 2, 1, 3).reshape(R, B, sd)
        gate = mx.sigmoid(hn[..., sd:2 * sd] + en[..., 3 * sd:4 * sd] + hv["gate_bias"])
        msg = gate * (agg + en[..., 2 * sd:3 * sd])
        u = msg if u_prev is None else mx.sigmoid(hv["rec_bias"]) * u_prev + msg
        u_mod = (u * (1.0 + mx.tanh(hn[..., 2 * sd:3 * sd]))).astype(BF16)
        return e_in, u, u_mod, mx.concatenate([en[..., 4 * sd:5 * sd].astype(BF16), u.astype(BF16)], axis=-1)

    # ---------------- graph ----------------
    def _graph(self, inp: BatchInputs, sampling, key) -> BatchDraft:
        d, cfg = self.d, self.d.cfg
        H, B, eps = cfg.hidden_size, cfg.num_proposals, cfg.rms_norm_eps
        anc = inp.anchor.reshape(-1).astype(mx.int32)
        R = anc.shape[0]
        raw_e = d.embed.rows(anc)                                                            # [R, H]
        h_prev, aux = inp.h_prev.astype(BF16), inp.aux.astype(BF16)
        aux_cat = mx.concatenate([_rms(aux[:, i], d.aux_norm_w[i], eps) for i in range(5)], axis=-1)
        h_fused = (h_prev + _lin(_silu_f32(_lin(aux_cat, d.aux_down)).astype(BF16), d.aux_up)).astype(BF16)
        ef = raw_e.astype(F32)
        e_sq = mx.mean(ef * ef, axis=-1, keepdims=True)
        anc_rms = mx.sqrt(mx.maximum(e_sq, 1e-6))[..., None]
        en = ef * mx.rsqrt(e_sq + eps)
        mtp = _lin(mx.concatenate([(en * d.mtp_ew.astype(F32)).astype(BF16), _rms(h_fused, d.mtp_hw, eps)], axis=-1), d.mtp_eh)
        si = mx.concatenate([(en * d.si_ew.astype(F32)).astype(BF16), _rms(h_fused, d.si_hw, eps)], axis=-1)
        si_lat = _silu_f32(_lin(si, d.si_down)).astype(BF16).reshape(R, 6, 1, -1)
        tail = (si_lat.astype(F32) @ d.si_up.astype(F32))[:, :, 0].astype(BF16)              # [R, 6, H]
        taps6 = mx.concatenate([aux, h_prev[:, None]], axis=1)
        raw_ctx = (_lin(taps6.reshape(R, 6 * H), d.ctx_proj)[:, None]
                   + (d.probs_5x6.astype(F32) @ taps6.astype(F32)).astype(BF16)).astype(BF16)
        ctx5 = _rms(raw_ctx, d.ctx_norm_w, eps)
        ctx = [_lin(ctx5[:, l], d.w_ctx_inject[l])[:, None] for l in range(cfg.num_hidden_layers)]
        h0 = (raw_e + mtp).astype(BF16)[:, None]
        hs = (anc_rms * (d.si_embed.astype(F32) + tail.astype(F32))).astype(BF16)
        h = (mx.concatenate([h0, hs], axis=1) + ctx[0]).astype(BF16)
        hn = _rms(h, d.layers[0]["in_norm"], eps)
        ang = (inp.pos[:, None] + mx.arange(B)).astype(F32)[..., None] * d.rope_inv_freq
        cos, sin = mx.cos(ang), mx.sin(ang)                                                  # [R, B, 32]
        q_steer = u_spine = e_in = None
        for li, lp in enumerate(d.layers):
            res = h
            ak = _lin(hn, lp["attn_proj"])
            hc = self._conv_prep(hn, ak, lp["attn_base"])
            ao, stats = self._qsa(lp, hc, q_steer, inp.keys[li], inp.values[li], inp.mask[li], cos, sin)
            ao = (ao + _lin(_silu_f32(_lin(ao, lp["oad_down"])).astype(BF16), lp["oad_up"])).astype(BF16)
            g = lp["gdn"]
            if g is not None:
                gi = self.gdn_layers.index(g["target_lid"])
                go = self._gdn(g, hc, q_steer, inp.state[gi], inp.bnd_x[gi], inp.bnd_valid)
                lat = _silu_f32(_lin(hc, g["h_down"]).astype(F32) + stats @ g["s_down_w"].T + g["s_down_b"]).astype(BF16)
                dyn = _lin(lat, g["gate_up"]).astype(F32)
                ao = (ao + (go.astype(F32) * (g["base_scale"] + 0.5 * mx.tanh(dyn))).astype(BF16)).astype(BF16)
            h = self._conv_finish(ao, ak, lp["attn_base"], res)
            hn = _rms(h, lp["post_norm"], eps)
            res = h
            mk = _lin(hn, lp["mlp_proj"])
            hc = self._conv_prep(hn, mk, lp["mlp_base"])
            mo = _lin(_swiglu(_lin(hc, lp["w_gu"]), cfg.dense_intermediate_size), lp["w_down"])
            h = self._conv_finish(mo, mk, lp["mlp_base"], res)
            if li == cfg.num_hidden_layers - 1:
                hn = _rms(h, d.final_norm, eps)
                break
            if cfg.enable_qsp_bridge:
                hv = d.hops[li]
                e_in, u_spine, u_mod, steer_in = self._hop(hv, h, raw_e, u_spine)
                hf = h.astype(F32)
                rmsv = mx.sqrt(mx.maximum(mx.mean(hf * hf, axis=-1, keepdims=True), 1e-30))
                h = (hf + rmsv * hv["write_scale"] * _lin(u_mod, hv["write_proj"]).astype(F32)).astype(BF16)
                q_steer = _lin(steer_in, hv["steer_out"])
            h = (h + ctx[li + 1]).astype(BF16)
            hn = _rms(h, d.layers[li + 1]["in_norm"], eps)
        # shortlist, then the causal tail walk
        p1 = d.lm_head.matmul_t(hn.reshape(R * B, H)).astype(F32)
        K = min(cfg.pass1_topk_cand, p1.shape[-1])
        cand = (_mk.shortlist(p1, K) if d.fast_shortlist
                else mx.argpartition(-p1, kth=K - 1, axis=-1)[:, :K].astype(mx.int32)).reshape(R, B, K)
        nh = cfg.tail_num_heads
        hdt = H // nh
        ks, vs, toks, conf, logqs = [], [], [], [], []
        keys = None if sampling is None else mx.random.split(key, B)
        cur = anc
        for s in range(B):
            e_cur, w_cur = d.embed.rows(cur), d.lm_head.rows(cur)
            m = hn[:, s]
            if u_spine is not None:
                diff = (e_cur.astype(F32) - e_in[:, s].astype(F32)).astype(BF16)
                inn = mx.concatenate([_rms(diff, d.innov_norm, eps), _rms(u_spine[:, s].astype(BF16), d.spine_norm, eps)], axis=-1)
                m = (m + _lin(_silu_f32(_lin(inn, d.innov_down)).astype(BF16), d.innov_up)).astype(BF16)
            cat = mx.concatenate([_rms(m, d.tail_hn, eps), _rms(e_cur, d.tail_en, eps), _rms(w_cur, d.tail_ln, eps)], axis=-1)
            gu = _lin(cat, d.tail_gu)
            m2 = (m + _lin(_swiglu(gu, gu.shape[-1] // 2), d.tail_down)).astype(BF16)
            qkv = _lin(_rms(m2, d.tail_pfx_norm, eps), d.tail_qkv).astype(F32).reshape(R, 3, nh, hdt)
            ks.append(qkv[:, 1])
            vs.append(qkv[:, 2])
            kk, vv = mx.stack(ks, axis=2), mx.stack(vs, axis=2)                              # [R, nh, s+1, hd]
            sc = (qkv[:, 0][:, :, None] @ kk.swapaxes(-1, -2)) * (hdt ** -0.5) + d.tail_alibi[:, s, : s + 1][:, None]
            ao = (mx.softmax(sc, axis=-1) @ vv)[:, :, 0].astype(BF16).reshape(R, H)
            x = (m2 + _lin(ao, d.tail_pfx_o)).astype(BF16)
            scores = d.lm_head.dot(cand[:, s], x)                                            # [R, K]
            if sampling is None:
                pick = mx.argmax(scores, axis=-1, keepdims=True)
                conf.append(mx.max(mx.softmax(scores, axis=-1), axis=-1))
            else:
                logq = _filtered_logq(scores, sampling)
                pick = mx.random.categorical(logq, axis=-1, key=keys[s])[:, None]
                conf.append(mx.exp(mx.max(logq, axis=-1)))
                logqs.append(logq)
            cur = mx.take_along_axis(cand[:, s], pick, axis=-1)[:, 0].astype(mx.int32)
            toks.append(cur)
        out = BatchDraft(mx.stack(toks, axis=1), mx.stack(conf, axis=1))
        return out if sampling is None else out._replace(cand_ids=cand, cand_logq=mx.stack(logqs, axis=1))


def _filtered_logq(scores, sampling):
    """log q of each request's temperature / top-p / min-p / top-k sampler over its candidates."""
    t, top_p, min_p, top_k = [sampling[:, i:i + 1] for i in range(4)]
    greedy = t <= 1e-5
    p = mx.softmax(scores / mx.maximum(t, 1e-5), axis=-1)
    order = mx.argsort(-p, axis=-1)
    ps = mx.take_along_axis(p, order, axis=-1)
    rank = mx.arange(p.shape[-1])[None]
    keep = ((mx.cumsum(ps, axis=-1) - ps < top_p) | (top_p <= 0)) & (ps >= min_p * ps[:, :1]) \
        & ((rank < top_k) | (top_k <= 0)) & ~(greedy & (rank > 0))
    ps = mx.where(keep | (rank == 0), ps, 0.0)
    ps = ps / mx.sum(ps, axis=-1, keepdims=True)
    q = mx.put_along_axis(mx.zeros_like(p), order, ps, axis=-1)
    return mx.log(q)
