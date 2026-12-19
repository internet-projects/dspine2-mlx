"""DSpine2 as a block drafter inside oMLX's own batched engine.

oMLX already schedules many requests, verifies their draft blocks in one target pass and rolls every
request's cache back to its own accepted length. Its drafter slot normally holds a DFlash model that
only reads layer outputs; DSpine2 also reads the target's attention K/V and DeltaNet states. Both are
taken here from the committed target cache right after each rollback, so no second copy is kept.

``install()`` makes oMLX load a ``Qwen4DSpine2DraftModel`` checkpoint through this module when it is
configured as the model's ``dflash_draft_model``. Nothing inside the omlx package is edited.
"""

from __future__ import annotations

import json
import logging
import math
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Sequence

import mlx.core as mx

from .batch import BatchDrafter, BatchInputs
from .drafter import DSpine2Config, DSpine2Drafter, RowTable

logger = logging.getLogger("omlx.dspine2")
BUCKET = 256


class _Row:
    """Drafter side of one request: the newest target rows and its committed length."""

    __slots__ = ("segs", "end", "blocks")

    def __init__(self):
        self.segs: List[mx.array] = []        # [K layers, n, H] pieces, newest last; >= 3 rows kept
        self.end: Optional[int] = None        # committed target length, None while unknown
        self.blocks: Dict[int, mx.array] = {}  # sparse layer -> normalized block keys (long prompts)

    def push(self, captured: Sequence[mx.array], row: int = 0) -> None:
        n = int(captured[0].shape[1])
        if not n:
            return
        self.segs.append(mx.stack([c[row, max(0, n - 3):] for c in captured]))
        while len(self.segs) > 1 and sum(s.shape[1] for s in self.segs[1:]) >= 3:
            self.segs.pop(0)
        if self.end is not None:
            self.end += n


class BreakEvenController:
    """Depth policy of one lone request: whole blocks while they beat plain decoding, else hand back.

    The block length itself comes from the confidence sizer. Here the request's recent tokens per ms are
    compared with the plain step time this process measured, so a request that drafts badly returns to
    plain decoding after a few checks. oMLX retries later with a growing pause.
    """

    EXIT_MARGIN = 1.0
    MEMORY = 0.9             # about ten checks
    PRIOR_CHECKS = 3
    MIN_CHECKS = 6

    def __init__(self, depth: int, plain_ms):
        self.cur = self.max_depth = depth
        self._plain_ms = plain_ms
        self._warmup: list = []
        self.t: Dict[int, float] = {}
        self.cycles = self.exit_streak = 0
        self.started_ts = time.monotonic()
        self._at: Optional[float] = None
        self._tokens = self._ms = 0.0

    def observe(self, used, accepted, cycle_ms, time_sample=True):
        now = time.perf_counter()
        before, self._at = self._at, now
        self.cycles += 1
        plain = self._plain_ms()
        if before is None or not time_sample:
            return
        ms = (now - before) * 1000
        if not self._ms:
            self._tokens, self._ms = 1.15 * self.PRIOR_CHECKS * 22.0 / plain, self.PRIOR_CHECKS * 22.0
        if ms > 4 * 22.0:                     # another request's prompt ran in between
            return
        self._tokens = self._tokens * self.MEMORY + accepted + 1
        self._ms = self._ms * self.MEMORY + ms
        losing = self.cycles >= self.MIN_CHECKS and self._tokens * plain < self._ms
        self.exit_streak = self.exit_streak + 1 if losing else 0

    def should_exit(self) -> bool:
        return self.exit_streak >= 2

    def describe(self) -> str:
        return f"checks={self.cycles} tok/ms={self._tokens / max(self._ms, 1e-6):.4f} plain_ms={self._plain_ms():.2f}"


class DSpine2BlockDrafter:
    """The drafter interface of ``omlx.speculative.dflash.DFlashDrafter``, backed by DSpine2."""

    kind = "dspine2"
    causal = True
    sizes_verify = True
    reads_block = True
    scope_uids: Optional[tuple] = None
    vocabulary = None
    window = 4                      # prompt rows captured at prefill: three for the convolutions

    def __init__(self, language_model, path: str, *, bits: int = 4, adaptive: bool = True, sizer: bool = True):
        from omlx.speculative.dflash.depth import SizerStats

        cfg = DSpine2Config.from_dict(json.loads((Path(path) / "config.json").read_text()))
        tm = language_model.model
        head = tm.embed_tokens if language_model.args.tie_word_embeddings else language_model.lm_head
        core = DSpine2Drafter.from_pretrained(path, RowTable(tm.embed_tokens), RowTable(head))
        if bits:
            logger.info("DSpine2: %.2f GB of projections now %d-bit", core.quantize(bits), bits)
        self.cfg, self.core, self.net = cfg, core, BatchDrafter(core)
        self.model = SimpleNamespace(config=SimpleNamespace(target_layer_ids=list(cfg.target_layer_ids)),
                                     embed_tokens=None, lm_head=None)
        self.source_path = path
        self.layers = tm.layers
        self.block_size = self.fixed_block = cfg.num_proposals + 1
        self.depth = cfg.num_proposals
        self.adaptive = adaptive
        self.sizer = sizer
        self.context_copy = True
        self.wide_after_one_window = True
        n = len(self.layers)
        need = sorted(set(cfg.aux_capture_layers) | set(cfg.qsa_target_layers) | set(self.net.gdn_layers))
        # oMLX returns layer l's mixed input under id l - 1, and the LM-head input under id n - 1.
        self.target_layer_ids = [l - 1 for l in need] + [n - 1]
        at = {l: i for i, l in enumerate(need)}
        self._aux = mx.array([at[l] for l in cfg.aux_capture_layers])
        self._qsa = [at[l] for l in cfg.qsa_target_layers]
        self._gdn = [at[l] for l in self.net.gdn_layers]
        ind = self.layers[cfg.qsa_target_layers[0]].self_attn.indexer
        self._cr, self._topk = int(ind.compress_ratio), int(ind.block_topk)
        self._rows: Dict[Any, _Row] = {}
        self._seeds: Dict[str, _Row] = {}
        self._uids: Dict[str, Any] = {}
        self._step_ms = 7.6                   # lone plain step, refreshed from real steps
        self._seen = (None, 0.0)
        self._sizer_stats = {True: SizerStats(), False: SizerStats()}

    # ---------------- request bookkeeping (called by oMLX) ----------------
    def _row(self, uid) -> _Row:
        return self._rows.setdefault(uid, _Row())

    def _caps(self, captured):
        return captured[: len(self.target_layer_ids)]

    def seed(self, uid, captured) -> None:
        if captured:
            self._row(uid).push(self._caps(captured))

    extend_seed = seed

    def extend_context(self, state, captured) -> None:
        self.seed(state.uid, captured)

    def observe(self, uids: Iterable[Any], captured) -> None:
        now = time.perf_counter()
        uids = tuple(uids)
        before, at = self._seen
        self._seen = (uids, now)
        if len(uids) == 1 and before == uids:
            ms = (now - at) * 1000
            if 0.5 * self._step_ms < ms < 2 * self._step_ms:
                self._step_ms += 0.05 * (ms - self._step_ms)
        if captured:
            for i, uid in enumerate(uids):
                self._row(uid).push(self._caps(captured), i)

    def seed_request(self, request_id, captured, position=None) -> None:
        row = self._seeds.setdefault(request_id, _Row())
        if row.end is None and position is not None:
            row.end = int(position)
        row.push(self._caps(captured))

    def prepare_request(self, request_id, prompt_tokens, cached) -> int:
        if cached > 0 and request_id not in self._seeds:
            self._seeds[request_id] = row = _Row()
            row.end = int(cached)
        return 0

    def bind_uid(self, request_id, uid) -> None:
        self._uids[request_id] = uid
        row = self._seeds.pop(request_id, None)
        if row is not None:
            self._rows[uid] = row

    def release_request(self, request_id, tokens=None) -> None:
        self._seeds.pop(request_id, None)
        self._uids.pop(request_id, None)

    def release(self, uids) -> None:
        for uid in list(uids):
            self._rows.pop(uid, None)

    def reset_rows(self) -> None:
        self._rows.clear()
        self._uids.clear()

    def clear(self) -> None:
        self.reset_rows()
        self._seeds.clear()

    def context_length(self, uid) -> int:
        row = self._rows.get(uid)
        return 0 if row is None or row.end is None else row.end

    def discard_predraft(self) -> None:
        pass

    @contextmanager
    def decode_scope(self, uids):
        before, self.scope_uids = self.scope_uids, tuple(uids)
        try:
            yield
        finally:
            self.scope_uids = before

    # ---------------- block length ----------------
    def batch_depth_limit(self, states) -> int:
        return self.depth

    def depth_controller_factory(self, gen_batch):
        return lambda depth: BreakEvenController(depth, lambda: self._step_ms)

    def depth_sizer(self, gen_batch, depth: int):
        """oMLX's confidence sizer: cuts a lone request's block where more rows stop paying."""
        if not self.sizer:
            return None
        from omlx.patches.mlx_lm_mtp import batch_generator as bg
        from omlx.speculative.dflash.depth import ConfidenceSizer

        greedy = bool(bg._is_greedy(gen_batch))
        offsets = bg._prompt_priming._row_offsets(gen_batch.prompt_cache, 1)
        return ConfidenceSizer(self._sizer_stats[greedy], depth, self.depth, greedy=greedy,
                               context=int(offsets[0]) if offsets else 0, reads=True)

    # ---------------- target cache reads ----------------
    @staticmethod
    def _kv(entry, idx: int, end: int):
        """(keys, values, index keys, first column) of one request; columns may extend past ``end``."""
        kv = getattr(entry, "kv_cache", None)
        if kv is None:
            return entry.keys, entry.values, entry._index_keys, 0
        tails = entry.ragged_tails()
        left = int(kv._idx) - (int(tails[idx]) if tails else 0) - end
        return kv.keys, kv.values, entry._index_keys, left

    def _select(self, row: _Row, li: int, index_keys, idx: int, left: int, a: int, hidden):
        """Positions and validity of the ``k_sel`` K/V rows a long prompt's draft reads (no CPU wait)."""
        cfg = self.cfg
        lid = cfg.qsa_target_layers[li]
        ind, cr = self.layers[lid].self_attn.indexer, self._cr
        nb = a // cr
        have = row.blocks.get(lid)
        h = 0 if have is None else have.shape[0]
        if h < nb:
            raw = index_keys[idx, left + h * cr: left + nb * cr]
            pooled = mx.mean(raw.reshape(nb - h, cr, -1).astype(mx.float32), axis=1).astype(raw.dtype)
            pooled = ind._apply_rope(ind.k_layernorm(pooled)[None, None], (mx.arange(h, nb, dtype=mx.int32) * cr)[None])[0, 0]
            have = pooled if have is None else mx.concatenate([have, pooled], axis=0)
            row.blocks[lid] = have
        qk = ind.index_qk_proj(hidden.reshape(1, 1, -1)).reshape(1, 1, ind.n_heads + ind.kv_heads, ind.head_dim)
        q = ind._apply_rope(ind.q_layernorm(qk[:, :, : ind.n_heads]).transpose(0, 2, 1, 3), mx.array([[a - 1]], dtype=mx.int32))
        sc = q.astype(mx.float32) @ have.astype(mx.float32).T
        sc = mx.sum(mx.maximum(sc, 0), axis=1)[0, 0] / math.sqrt(ind.head_dim)
        order = mx.argsort(-sc)[: min(self._topk, nb)].astype(mx.int32)
        pos = (order[:, None] * cr + mx.arange(cr, dtype=mx.int32)[None]).reshape(-1)
        tail, cap = a - cfg.w_loc, cfg.k_sel - cfg.w_loc
        ok = pos < tail
        rank = mx.cumsum(ok.astype(mx.int32))
        ok = ok & (rank <= cap)                                  # the first ``cap`` in score order
        m = pos.shape[0]
        if m > cap:
            pick = mx.argsort(mx.where(ok, rank, cap + 1 + mx.arange(m)))[:cap]
            pos, ok = pos[pick], ok[pick]
        elif m < cap:
            pos, ok = mx.pad(pos, (0, cap - m)), mx.pad(ok, (0, cap - m))
        pos = mx.concatenate([mx.where(ok, pos, 0), mx.arange(tail, a, dtype=mx.int32)])
        return pos, mx.concatenate([ok, mx.ones((cfg.w_loc,), dtype=mx.bool_)])

    def _inputs(self, jobs) -> BatchInputs:
        cfg, R = self.cfg, len(jobs)
        rows, where = [], []
        for gen_batch, state, captured, _, _ in jobs:
            row = self._row(state.uid)
            if captured:
                row.push(self._caps(captured))
            cache = gen_batch.prompt_cache
            entry = cache[cfg.qsa_target_layers[0]]
            many = int(cache[self.net.gdn_layers[0]][1].shape[0]) > 1
            idx = int(gen_batch._dspine2_row) if many else 0
            if getattr(entry, "kv_cache", None) is None:
                row.end = int(entry.offset)
            elif row.end is None:
                row.end = int(entry.offset[idx].item())
            rows.append(row)
            where.append((cache, idx))
        hist, valid = [], []
        for row in rows:                                              # [K, 3, H], oldest first
            s = row.segs[0] if len(row.segs) == 1 else mx.concatenate(row.segs, axis=1)
            s = s[:, -3:]
            n = s.shape[1]
            hist.append(s if n == 3 else mx.pad(s, [(0, 0), (3 - n, 0), (0, 0)]))
            valid.append([False] * (3 - n) + [True] * n)
        T = mx.stack(hist)                                            # [R, K, 3, H]
        last = T[:, :, 2]
        ends = [row.end for row in rows]
        shared = all(c is where[0][0] for c, _ in where) and [i for _, i in where] == list(range(R))
        N = min(cfg.k_sel, -(-max(ends) // BUCKET) * BUCKET)
        ar = mx.arange(N)
        short = ar < mx.array(ends)[:, None]
        keys, values, masks = [], [], []
        for li, lid in enumerate(cfg.qsa_target_layers):
            ks, vs, ms = [], [], []
            for r, (row, (cache, idx)) in enumerate(zip(rows, where)):
                K, V, index_keys, left = self._kv(cache[lid], idx, row.end)
                if row.end <= cfg.k_sel:
                    k, v = K[idx, :, left: left + N], V[idx, :, left: left + N]
                    if k.shape[1] < N:
                        w = [(0, 0), (0, N - k.shape[1]), (0, 0)]
                        k, v = mx.pad(k, w), mx.pad(v, w)
                    ms.append(short[r])
                else:
                    pos, ok = self._select(row, li, index_keys, idx, left, row.end, last[r, self._qsa[li]])
                    k, v = mx.take(K[idx], pos + left, axis=1), mx.take(V[idx], pos + left, axis=1)
                    ms.append(ok)
                ks.append(k)
                vs.append(v)
            keys.append(mx.stack(ks))
            values.append(mx.stack(vs))
            masks.append(short if max(ends) <= cfg.k_sel else mx.stack(ms))
        state = []
        for l in self.net.gdn_layers:
            if shared and int(where[0][0][l][1].shape[0]) == R:
                state.append(where[0][0][l][1])
            else:
                state.append(mx.stack([c[l][1][i] for c, i in where]))
        return BatchInputs(
            anchor=mx.concatenate([j[3].reshape(-1)[-1:] for j in jobs]).astype(mx.int32),
            pos=mx.array(ends, dtype=mx.int32), h_prev=last[:, -1], aux=mx.take(last, self._aux, axis=1),
            keys=keys, values=values, mask=masks, state=state, bnd_x=[T[:, i] for i in self._gdn],
            bnd_valid=mx.array(valid))

    # ---------------- drafting ----------------
    def draft(self, jobs: Sequence[tuple]) -> None:
        """Draft the next block of every request whose cycle just committed."""
        from omlx.patches.mlx_lm_mtp import batch_generator as bg
        from omlx.speculative.dflash.selection import GreedyDraft

        if not jobs:
            return
        self._seen = (None, 0.0)
        inp = self._inputs(jobs)
        greedy = [bool(bg._is_greedy(j[0])) for j in jobs]
        sampling = key = None
        if not all(greedy):
            par = []
            for j, g in zip(jobs, greedy):
                s = None if g else bg._resolve_draft_sampler(j[0], j[1])
                par.append([0.0] * 4 if g else [float(getattr(s, a, 0.0) or 0.0) for a in ("temp", "top_p", "min_p", "top_k")])
            sampling = mx.array(par, dtype=mx.float32)
            key = mx.random.randint(0, 2**31 - 1, (2,)).astype(mx.uint32)
        out = self.net(inp, sampling=sampling, key=key)
        ev = [out.tokens, out.conf]
        for i, (j, g) in enumerate(zip(jobs, greedy)):
            st = j[1]
            st.drafts = st.block_drafts = out.tokens[i].astype(mx.uint32)
            st.draft_lps = []
            if g:
                st.draft_accept_lps = GreedyDraft(out.conf[i])
            else:
                q = bg.SparseDraftQ(out.cand_ids[i], out.cand_logq[i], self.cfg.vocab_size)
                q.conf = out.conf[i]
                st.draft_accept_lps = q
                ev += [q.ids, q.logq]
            ev.append(st.drafts)
        mx.async_eval(*ev)


def install(*, bits: int = 4, adaptive: bool = True, sizer: bool = True, draft_up_to: int = 1) -> None:
    """Teach this process's oMLX to load DSpine2 checkpoints as block drafters.

    Groups larger than ``draft_up_to`` requests decode plainly: one shared step already fills the GPU,
    and checking a block for each request costs more than its accepted tokens save.
    """
    import omlx.engine_pool as pool
    from omlx.patches.mlx_lm_mtp import batch_generator as bg

    stock_load, stock_row = pool.load_dflash_drafter, bg._make_row_batch

    def load(path, target_model, **kw):
        cfg = Path(path) / "config.json"
        if cfg.is_file() and "Qwen4DSpine2DraftModel" in (json.loads(cfg.read_text()).get("architectures") or []):
            d = DSpine2BlockDrafter(getattr(target_model, "language_model", target_model), str(path), bits=bits,
                                    adaptive=adaptive, sizer=sizer)
            logger.info("DSpine2 drafter loaded: path=%s block=%d layers=%s", path, d.block_size, d.target_layer_ids)
            return d
        return stock_load(path, target_model, **kw)

    def row_batch(gen_batch, idx, **kw):
        row = stock_row(gen_batch, idx, **kw)
        row._dspine2_row = idx
        return row

    from omlx.patches.mlx_lm_mtp.batch_policy import ParkMemory

    stock_seed = ParkMemory.seed

    def seed(self, policy):
        if adaptive and len(policy.uids) > draft_up_to:
            policy.standard_warmup = 0
            policy.start_parked(1 << 30, next_cooldown=4096)
        else:
            stock_seed(self, policy)

    ParkMemory.seed = seed
    pool.load_dflash_drafter = load
    bg._make_row_batch = row_batch
