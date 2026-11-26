# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Align-mode Mamba state restore at the scheduler / model-runner boundary.

The real scheduler drives a shadow of the V2 model runner's Mamba path: the
append-only worker block tables, block zeroing and copy-on-write copies, and
the real align preprocess, pre-copy, accepted-count scatter and boundary
postprocess kernels (Triton, run on CPU). The forward is replaced by a
content-addressed fake: each written state block holds the fingerprint of the
salted token prefix it summarizes, and every row that reads an initial state
checks that its block holds the fingerprint of its own computed prefix.

That checks three properties per step:

1. A request that hits a prefix restores exactly the state written for that
   prefix.
2. A freshly allocated state block never carries a previous owner's bytes into
   a read (Mamba blocks are not zeroed, and freed blocks are reused LIFO).
3. A pre-copy that is skipped while its row needs the state fails loudly.
"""

import hashlib
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from unittest.mock import MagicMock

import pytest
import torch

from vllm.model_executor.layers.mamba.mamba_utils import get_temporal_copy_spec
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, MambaSpec
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager
from vllm.v1.worker import mamba_utils
from vllm.v1.worker.gpu.model_states.mamba_hybrid import _scatter_num_accepted_kernel
from vllm.v1.worker.mamba_utils import (
    MambaSpecDecodeGPUContext,
    preprocess_mamba_align_fused_kernel,
)

from .utils import EOS_TOKEN_ID, create_scheduler, new_kv_cache_group

pytestmark = pytest.mark.cpu_test

BLOCK = 16
MASK = (1 << 62) - 1
# State block columns: fingerprint, prefix length, writer, step.
FP, POS, WRITER, STEP = range(4)


def _hybrid_scheduler(
    num_blocks: int,
    num_spec: int,
    max_num_seqs: int,
    async_scheduling: bool,
    mamba_block: int,
) -> Scheduler:
    """FA (hash-block sized) + two align-mode Mamba groups. A Mamba block
    larger than the hash block enables fine-grained (partial) prefix hits."""
    base = create_scheduler(
        model="Qwen/Qwen3-0.6B",
        enable_prefix_caching=True,
        num_speculative_tokens=num_spec or None,
        speculative_method="ngram_gpu" if num_spec else None,
        block_size=mamba_block,
        num_blocks=num_blocks,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=2 * mamba_block if mamba_block > BLOCK else 96,
        max_model_len=2048,
        async_scheduling=async_scheduling,
    )
    vllm_config = base.vllm_config
    vllm_config.cache_config.mamba_block_size = mamba_block
    mamba = MambaSpec(block_size=mamba_block, shapes=((4,),), dtypes=(torch.int64,))
    mamba_config = MambaManager.config(
        enable_prefix_caching=True, num_speculative_blocks=num_spec
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["fa"],
                AttentionSpec(
                    block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32
                ),
            ),
            new_kv_cache_group(["gdn0"], mamba, mamba_config),
            new_kv_cache_group(["gdn1"], mamba, mamba_config),
        ],
    )
    cls = AsyncScheduler if async_scheduling else Scheduler
    return cls(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=mamba_block,
        hash_block_size=BLOCK,
        collect_stats=True,
    )


def _group_spec(kv_cache_config: KVCacheConfig, gid: int):
    (spec,) = set(kv_cache_config.kv_cache_groups[gid].kv_cache_specs.values())
    return spec


def _mamba_group_ids(kv_cache_config: KVCacheConfig) -> list[int]:
    return [
        gid
        for gid in range(len(kv_cache_config.kv_cache_groups))
        if isinstance(_group_spec(kv_cache_config, gid), MambaSpec)
    ]


@dataclass
class _Req:
    salt: str
    writer: int
    tokens: list[int]
    prefill_len: int
    slot: int
    fps: list[int] = field(default_factory=list)
    drafts: list[int] = field(default_factory=list)

    def fp(self, n: int) -> int:
        """Fingerprint of the salted prefix tokens[:n]."""
        if not self.fps:
            seed = hashlib.sha256(self.salt.encode()).digest()
            self.fps.append(int.from_bytes(seed[:8], "little") & MASK)
        while len(self.fps) <= n:
            h = self.fps[-1]
            self.fps.append(
                ((h * 1000003) ^ (self.tokens[len(self.fps) - 1] + 1)) & MASK
            )
        return self.fps[n]


def _extend_fp(h: int, toks: list[int]) -> list[int]:
    out = []
    for t in toks:
        h = ((h * 1000003) ^ (t + 1)) & MASK
        out.append(h)
    return out


class ShadowMambaRunner:
    """The V2 model runner's Mamba align path with a fingerprinting forward."""

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        num_spec: int,
        max_num_reqs: int,
        max_blocks_per_req: int,
        rnd: random.Random,
        salts: dict[str, str],
        skip_precopy: Callable[[str], bool] | None = None,
    ):
        self.cfg = kv_cache_config
        self.num_spec = num_spec
        self.rnd = rnd
        self.salts = salts
        self.skip_precopy = skip_precopy
        self.mamba_gids = _mamba_group_ids(kv_cache_config)
        self.block_size = _group_spec(kv_cache_config, self.mamba_gids[0]).block_size
        num_blocks = kv_cache_config.num_blocks
        # One physical page per block id, shared by every group's layer, as
        # in the real hybrid allocation.
        self.state = torch.zeros(num_blocks, 4, dtype=torch.int64)
        forward_context = {}
        for gid in self.mamba_gids:
            for name in kv_cache_config.kv_cache_groups[gid].layer_names:
                layer = MagicMock(use_replayssm_trackers=False)
                layer.kv_cache = [self.state]
                forward_context[name] = layer
        spec = _group_spec(kv_cache_config, self.mamba_gids[0])
        copy_funcs = {spec.mamba_type: (get_temporal_copy_spec,)}
        dev = torch.device("cpu")
        self.ctx = MambaSpecDecodeGPUContext.create(
            max_num_reqs=max_num_reqs,
            kv_cache_config=kv_cache_config,
            copy_funcs=copy_funcs,
            forward_context=forward_context,
            device=dev,
        )
        self.bt = [
            torch.zeros(max_num_reqs, max_blocks_per_req, dtype=torch.int32)
            for _ in self.mamba_gids
        ]
        self.ctx.initialize_from_forward_context(
            kv_cache_config, forward_context, copy_funcs, self.bt, self.bt
        )
        self.nblk = torch.zeros(len(self.mamba_gids), max_num_reqs, dtype=torch.int64)
        self.state_idx = torch.zeros(max_num_reqs, dtype=torch.int32)
        self.src_col = torch.full((max_num_reqs,), -1, dtype=torch.int32)
        self.src_off = torch.zeros(max_num_reqs, dtype=torch.int32)
        self.num_accepted = torch.ones(max_num_reqs, dtype=torch.int32)
        self.num_computed = torch.zeros(max_num_reqs, dtype=torch.int32)
        self.free_slots = list(range(max_num_reqs - 1, -1, -1))
        self.reqs: dict[str, _Req] = {}
        self.writers: dict[int, str] = {0: "<zeroed>"}
        self.errors: list[str] = []
        self.hits = 0
        self.partial_hits = 0
        self.preemptions = 0
        self.hits_this_step = set()
        self.hit_rids: set[str] = set()
        self.precopy_skips: dict[str, int] = {}
        # A Mamba state provenance ledger fed the runner's tensors (optional).
        self.pv = None

    # -- request state -------------------------------------------------------

    def _remove(self, req_id: str) -> None:
        req = self.reqs.pop(req_id, None)
        if req is not None:
            self.free_slots.append(req.slot)

    def _append_blocks(self, slot: int, block_ids, overwrite: bool) -> None:
        for i, gid in enumerate(self.mamba_gids):
            ids = list(block_ids[gid])
            start = 0 if overwrite else int(self.nblk[i, slot])
            if ids:
                self.bt[i][slot, start : start + len(ids)] = torch.tensor(
                    ids, dtype=torch.int32
                )
            self.nblk[i, slot] = start + len(ids)

    def _update_states(self, out: SchedulerOutput, step: int) -> None:
        self.hits_this_step: set[str] = set()
        preempted = getattr(out, "preempted_req_ids", None) or set()
        self.preemptions += len(preempted)
        gone = out.finished_req_ids | preempted
        for req_id in sorted(gone):
            self._remove(req_id)
        for new in out.scheduled_new_reqs:
            self._remove(new.req_id)
            slot = self.free_slots.pop()
            tokens = list(new.prefill_token_ids or new.prompt_token_ids)
            n = new.num_computed_tokens
            writer = len(self.writers)
            self.writers[writer] = new.req_id
            self.reqs[new.req_id] = _Req(
                self.salts[new.req_id], writer, tokens, len(tokens), slot
            )
            self.num_computed[slot] = n
            self.num_accepted[slot] = 1
            self.state_idx[slot] = (n - 1) // self.block_size
            self._append_blocks(slot, new.block_ids, overwrite=True)
            if n > 0:
                self.hits += 1
                self.hits_this_step.add(new.req_id)
                self.hit_rids.add(new.req_id)
                self.partial_hits += n % self.block_size != 0
        cached = out.scheduled_cached_reqs
        for req_id, new_ids in zip(cached.req_ids, cached.new_block_ids):
            if new_ids is not None:
                self._append_blocks(self.reqs[req_id].slot, new_ids, overwrite=False)
        if out.new_block_ids_to_zero:
            self.state[torch.tensor(out.new_block_ids_to_zero)] = 0
        for copy in out.kv_cache_block_copies or ():
            self.state[copy.dst_block_id] = self.state[copy.src_block_id]
        if self.pv is not None:
            self.pv.on_scheduler_output(
                out, {rid: r.slot for rid, r in self.reqs.items()}
            )

    # -- one step ------------------------------------------------------------

    def _block(self, g: int, slot: int, col: int) -> int:
        if col < 0 or col >= self.bt[g].shape[1]:
            return -1
        return int(self.bt[g][slot, col])

    def execute(self, out: SchedulerOutput, step: int):
        self._update_states(out, step)
        req_ids = list(out.num_scheduled_tokens)
        if not req_ids:
            return ModelRunnerOutput(req_ids=[], sampled_token_ids=[]), None
        num_reqs = len(req_ids)
        slots = [self.reqs[r].slot for r in req_ids]
        idx_mapping = torch.tensor(slots, dtype=torch.int32)
        qs = [out.num_scheduled_tokens[r] for r in req_ids]
        qsl = torch.zeros(num_reqs + 1, dtype=torch.int32)
        qsl[1:] = torch.cumsum(torch.tensor(qs, dtype=torch.int32), 0)
        pre_n = [int(self.num_computed[s]) for s in slots]

        preprocess_mamba_align_fused_kernel[(1,)](
            idx_mapping,
            self.state_idx,
            self.num_computed,
            qsl,
            self.num_accepted,
            self.src_col,
            self.src_off,
            num_reqs,
            BLOCK_SIZE=256,
            MAMBA_BLOCK_SIZE=self.block_size,
        )
        # Why a pre-copy will not move this row's state, per group.
        skip_reason: dict[tuple[int, int], str] = {}
        for b, s in enumerate(slots):
            src, dst = int(self.src_col[s]), int(self.state_idx[s])
            if src < 0 or src == dst:
                continue
            for g in range(len(self.mamba_gids)):
                src_blk = self._block(g, s, src + int(self.src_off[s]))
                dst_blk = self._block(g, s, dst)
                if src_blk <= 0 or dst_blk <= 0:
                    reason = f"block id <= 0 (src {src_blk}, dst {dst_blk})"
                    skip_reason[(b, g)] = reason
                    self.precopy_skips[reason.split(" (")[0]] = (
                        self.precopy_skips.get(reason.split(" (")[0], 0) + 1
                    )
        precopy_rows = idx_mapping
        if self.skip_precopy is not None:
            # Negative control: drop the pre-copy for the chosen rows.
            precopy_rows = idx_mapping.clone()
            for i, r in enumerate(req_ids):
                if self.skip_precopy(r):
                    precopy_rows[i] = -1
        self.ctx.run_fused_precopy(
            num_reqs, self.state_idx, self.src_col, self.src_off, precopy_rows
        )
        if self.pv is not None:
            # The kernel's own inputs: a dropped row is dropped here too.
            self.pv.snap_precopy(
                req_ids,
                precopy_rows,
                self.num_computed,
                self.src_col,
                self.state_idx,
                self.src_off,
            )
        pv_spec: list[bool] = []
        pv_accepted = self.num_accepted[idx_mapping.long()].clone()

        sampled: list[list[int]] = []
        written: dict[int, str] = {}
        for b, (rid, s, q, n) in enumerate(zip(req_ids, slots, qs, pre_n)):
            req = self.reqs[rid]
            drafts = list(out.scheduled_spec_decode_tokens.get(rid, ()))
            if drafts and drafts[0] < 0:  # async placeholders: the worker's own
                # A request re-added after preemption has proposed nothing yet;
                # it verifies whatever its draft slots hold, all rejectable.
                while len(req.drafts) < len(drafts):
                    req.drafts.append(self.rnd.randrange(1, 900))
                drafts = req.drafts[: len(drafts)]
            prefilling = n < req.prefill_len
            # One new prompt token over existing context, padded with drafts,
            # runs as a spec-decode row (model runner prefill_runs_as_decode).
            if prefilling and n > 0 and drafts and q - len(drafts) == 1:
                prefilling = False
            spec_row = self.num_spec > 0 and not prefilling and q <= self.num_spec + 1
            pv_spec.append(spec_row)
            first = max((n + q - 1) // self.block_size, 0)
            chunk = req.tokens[n : n + q] if not spec_row else [req.tokens[n]] + drafts
            assert len(chunk) == q, (rid, n, q, len(req.tokens), drafts)
            chunk_fps = _extend_fp(req.fp(n), chunk)
            for g in range(len(self.mamba_gids)):
                if n > 0:
                    read_slot = int(self.num_accepted[s]) - 1 if spec_row else 0
                    blk = self._block(g, s, first + read_slot)
                    self._check_read(
                        rid,
                        req,
                        g,
                        s,
                        n,
                        first + read_slot,
                        blk,
                        step,
                        skip_reason.get((b, g)),
                    )
                writes = (
                    [(first + i, chunk_fps[i], n + i + 1) for i in range(q)]
                    if spec_row
                    else [(first, chunk_fps[-1], n + q)]
                )
                for col, fp, pos in writes:
                    blk = self._block(g, s, col)
                    if blk <= 0:
                        continue
                    prev = written.get(blk)
                    if prev is not None and prev != rid:
                        self.errors.append(
                            f"step {step}: block {blk} written by {prev} and {rid}"
                        )
                    written[blk] = rid
                    self.state[blk] = torch.tensor([fp, pos, req.writer, step])
            # Sample.
            if n + q < req.prefill_len:
                toks: list[int] = []
                n_after = n + q
            elif spec_row:
                k = self.rnd.randrange(0, len(drafts) + 1)
                toks = drafts[:k] + [self.rnd.randrange(1, 900)]
                n_after = n + k + 1
            else:
                toks = [self.rnd.randrange(1, 900)]
                n_after = n + q
            if spec_row:
                # tokens[n] is last step's sampled token; the accepted drafts
                # and the new token follow it.
                req.tokens = req.tokens[: n + 1] + toks
                del req.fps[n + 2 :]
            elif toks:
                req.tokens = req.tokens[: n + q] + toks
            sampled.append(toks)
            self.num_computed[s] = n_after

        if self.pv is not None:
            slots_n = 1 + self.num_spec
            seq_lens = torch.tensor(
                [n + q for n, q in zip(pre_n, qs)], dtype=torch.int32
            )
            aligned = torch.zeros(
                len(self.mamba_gids), num_reqs, slots_n, dtype=torch.int32
            )
            for b, s in enumerate(slots):
                first = max((int(seq_lens[b]) - 1) // self.block_size, 0)
                for g in range(len(self.mamba_gids)):
                    for i in range(slots_n):
                        aligned[g, b, i] = max(self._block(g, s, first + i), 0)
            self.pv.snap_forward(
                req_ids,
                seq_lens,
                torch.tensor(qs).numpy(),
                torch.tensor(pv_spec).numpy() if any(pv_spec) else None,
                pv_accepted,
                aligned,
            )
        num_sampled = torch.tensor([len(t) for t in sampled], dtype=torch.int32)
        _scatter_num_accepted_kernel[(num_reqs,)](
            idx_mapping, num_sampled, self.num_accepted
        )
        self.ctx.run_fused_postprocess_align(
            num_reqs, self.num_accepted, self.state_idx, self.num_computed, idx_mapping
        )
        if self.pv is not None:
            self.pv.snap_postprocess(
                num_reqs,
                idx_mapping,
                self.ctx.num_accepted_tokens_snapshot,
                self.state_idx,
                self.num_computed,
            )
        draft_ids = None
        if self.num_spec:
            dec, props = [], []
            for rid, toks in zip(req_ids, sampled):
                if toks:
                    req = self.reqs[rid]
                    req.drafts = [
                        self.rnd.randrange(1, 900) for _ in range(self.num_spec)
                    ]
                    dec.append(rid)
                    props.append(list(req.drafts))
            draft_ids = DraftTokenIds(dec, props)
        return ModelRunnerOutput(req_ids=req_ids, sampled_token_ids=sampled), draft_ids

    def _check_read(self, rid, req, g, slot, n, col, blk, step, skip) -> None:
        want = req.fp(n)
        if blk <= 0:
            self.errors.append(
                f"step {step}: {rid} reads its state at {n} from block {blk} "
                f"(group {g} col {col})"
            )
            return
        fp, pos, writer, wstep = self.state[blk].tolist()
        if fp == want:
            return
        owner = self.writers.get(writer, "?")
        kind = (
            "foreign owner"
            if writer and self.salts.get(owner) != req.salt
            else "stale state"
            if writer
            else "zeroed block"
        )
        self.errors.append(
            f"step {step}: {rid} (salt {req.salt}) reads {kind} at {n} from block "
            f"{blk} (group {g} col {col}): holds prefix {pos} written by {owner} "
            f"(salt {self.salts.get(owner)}) at step {wstep}"
            + (f"; pre-copy skipped: {skip}" if skip else "")
        )


def _run(
    seed: int,
    num_spec: int,
    async_scheduling: bool,
    num_blocks: int = 260,
    steps: int = 500,
    skip_precopy: str | None = None,
    mamba_block: int = BLOCK,
    make_ledger: Callable | None = None,
):
    init_none_hash(sha256)
    mamba_utils._TEMPORAL_TILES = 1  # tiling only splits the copy range
    rnd = random.Random(seed)
    scheduler = _hybrid_scheduler(
        num_blocks=num_blocks,
        num_spec=num_spec,
        max_num_seqs=6,
        async_scheduling=async_scheduling,
        mamba_block=mamba_block,
    )
    salts: dict[str, str] = {}
    runner = ShadowMambaRunner(
        scheduler.kv_cache_config,
        num_spec,
        max_num_reqs=8,
        max_blocks_per_req=2048 // BLOCK + num_spec + 8,
        rnd=random.Random(seed + 1000),
        salts=salts,
    )
    if make_ledger is not None:
        runner.pv = make_ledger(scheduler, runner)
    if skip_precopy == "all":
        runner.skip_precopy = lambda rid: True
    elif skip_precopy == "hits":
        runner.skip_precopy = lambda rid: rid in runner.hits_this_step
    hasher = get_request_block_hasher(BLOCK, sha256)
    convs = [
        {
            "salt": f"s{c % 6}",
            "tokens": [rnd.randrange(1, 900) for _ in range(rnd.randrange(40, 200))],
        }
        for c in range(8)
    ]
    # Two conversations share a salt and a prefix: legitimate cross-request hits.
    convs[7]["tokens"] = list(convs[1]["tokens"][:80]) + convs[7]["tokens"][:20]
    convs[7]["salt"] = convs[1]["salt"]
    live: dict[str, int] = {}
    n_req = 0
    pending: list = []
    for step in range(steps):
        while len(live) < 7 and rnd.random() < 0.5:
            c = rnd.randrange(len(convs))
            if c in live.values():
                continue
            conv = convs[c]
            if rnd.random() < 0.3:  # a sibling turn: same prefix, new question
                cut = rnd.randrange(len(conv["tokens"]) // 2, len(conv["tokens"]))
                prompt = conv["tokens"][:cut] + [
                    rnd.randrange(1, 900) for _ in range(5)
                ]
            else:
                prompt = conv["tokens"] + [
                    rnd.randrange(1, 900) for _ in range(rnd.randrange(3, 30))
                ]
            prompt = prompt[:1800]
            sp = SamplingParams(max_tokens=rnd.randrange(4, 60), ignore_eos=True)
            sp.update_from_generation_config({}, EOS_TOKEN_ID)
            rid = f"r{n_req}-c{c}"
            n_req += 1
            salts[rid] = conv["salt"]
            scheduler.add_request(
                Request(
                    request_id=rid,
                    prompt_token_ids=prompt,
                    sampling_params=sp,
                    pooling_params=None,
                    block_hasher=hasher,
                    cache_salt=conv["salt"],
                )
            )
            live[rid] = c
        out = scheduler.schedule()
        mro, drafts = runner.execute(out, step)
        if runner.errors:
            break
        pending.append((out, mro, drafts))
        # Async scheduling keeps one step in flight: step N+1 is scheduled
        # before step N's output is applied.
        while len(pending) > (1 if async_scheduling else 0):
            p_out, p_mro, p_drafts = pending.pop(0)
            scheduler.update_from_output(p_out, p_mro)
            if p_drafts is not None and not async_scheduling:
                running = {r.request_id for r in scheduler.running}
                keep = [i for i, r in enumerate(p_drafts.req_ids) if r in running]
                scheduler.update_draft_token_ids(
                    DraftTokenIds(
                        [p_drafts.req_ids[i] for i in keep],
                        [p_drafts.draft_token_ids[i] for i in keep],
                    )
                )
        if not async_scheduling:
            for r in scheduler.running:
                req = runner.reqs.get(r.request_id)
                if req is None:
                    continue
                n = int(runner.num_computed[req.slot])
                if r.num_computed_tokens != n:
                    runner.errors.append(
                        f"step {step}: shadow drifted for {r.request_id}: scheduler "
                        f"{r.num_computed_tokens} vs worker {n}"
                    )
        for rid in list(live):
            if rid not in scheduler.requests:  # finished and freed
                c = live.pop(rid)
                req = runner.reqs.get(rid)
                if req is not None:
                    convs[c]["tokens"] = req.tokens[:1700]
        if runner.errors:
            break
    return runner


CASES = [
    pytest.param(a, k, s, nb, id=f"{'async' if a else 'sync'}-k{k}-s{s}-b{nb}")
    for a in (False, True)
    for k in (0, 3)
    for s in range(4)
    for nb in (260, 120)
]


@pytest.mark.parametrize("async_scheduling,num_spec,seed,num_blocks", CASES)
def test_align_state_restore_and_block_reuse(
    async_scheduling, num_spec, seed, num_blocks
):
    runner = _run(seed, num_spec, async_scheduling, num_blocks=num_blocks)
    assert not runner.errors, "\n".join(runner.errors[:10])
    # The traffic must exercise the path under test: prefix hits. The small
    # pool evicts most cached prefixes, so it sees fewer.
    assert runner.hits >= (5 if num_blocks < 200 else 20), runner.hits
    print(
        f"seed {seed} spec {num_spec} blocks {num_blocks}: {runner.hits} hits, "
        f"{runner.preemptions} preemptions, precopy skips {runner.precopy_skips}"
    )


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("num_spec", [0, 3, 7])
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_align_state_restore_fine_grained_hits(async_scheduling, num_spec, seed):
    """Mamba block 4x the hash block: hits may land inside a Mamba block and
    restore through copy-on-write."""
    runner = _run(seed, num_spec, async_scheduling, mamba_block=4 * BLOCK)
    assert not runner.errors, "\n".join(runner.errors[:10])
    assert runner.hits >= 10, runner.hits
    print(
        f"seed {seed} spec {num_spec}: {runner.hits} hits "
        f"({runner.partial_hits} inside a block), "
        f"{runner.preemptions} preemptions, precopy skips {runner.precopy_skips}"
    )


@pytest.mark.parametrize("skip", ["all", "hits"])
@pytest.mark.parametrize("num_spec", [0, 3])
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_negative_control_missing_precopy_reads_stale_state(
    async_scheduling, num_spec, skip
):
    """Without the pre-copy a row reads whatever its fresh block held: the
    check must flag it, and for a prefix hit it must flag the hit row."""
    runner = _run(0, num_spec, async_scheduling, num_blocks=120, skip_precopy=skip)
    assert runner.errors, "the check cannot see a skipped pre-copy"
    first = runner.errors[0]
    print(first)
    assert any(k in first for k in ("foreign owner", "stale state", "zeroed")), first
    if skip == "hits":
        assert first.split(": ")[1].split(" ")[0] in runner.hit_rids, first
