# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Block ownership invariants for hybrid (attention + align-mode Mamba) prefix
caching under salted multi-turn traffic, spec decode and block-pool pressure.

A physical block id addresses the same page in every KV cache group, so a
block may be held by one group at a time, and a Mamba state block that a
request will write this step must not be readable by another request or sit
in the free queue. A violation is a cross-request state leak.
"""

import random

import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, MambaSpec
from vllm.v1.outputs import DraftTokenIds, ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from .utils import EOS_TOKEN_ID, create_scheduler, new_kv_cache_group

pytestmark = pytest.mark.cpu_test

BLOCK = 16


def _hybrid_scheduler(
    num_blocks: int, num_spec: int, max_num_seqs: int, async_scheduling: bool
) -> Scheduler:
    base = create_scheduler(
        model="Qwen/Qwen3-0.6B",
        enable_prefix_caching=True,
        num_speculative_tokens=num_spec or None,
        speculative_method="ngram_gpu" if num_spec else None,
        block_size=BLOCK,
        num_blocks=num_blocks,
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=96,
        max_model_len=2048,
        async_scheduling=async_scheduling,
    )
    vllm_config = base.vllm_config
    mamba = MambaSpec(block_size=BLOCK, shapes=((1, 1),), dtypes=(torch.float32,))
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
        block_size=BLOCK,
        collect_stats=True,
    )


def _check(scheduler: Scheduler, step: int) -> list[str]:
    mgr = scheduler.kv_cache_manager
    pool = mgr.block_pool
    free_ids = {b.block_id for b in pool.free_block_queue.get_all_free_blocks()}
    holders: dict[int, list[tuple[int, str, int]]] = {}
    for gid, stm in enumerate(mgr.coordinator.single_type_managers):
        for rid, blocks in stm.req_to_blocks.items():
            for col, b in enumerate(blocks):
                if not b.is_null:
                    holders.setdefault(b.block_id, []).append((gid, rid, col))
    errors = []
    for bid, hs in holders.items():
        groups = {g for g, _, _ in hs}
        if len(groups) > 1:
            errors.append(
                f"step {step}: block {bid} held by groups {sorted(groups)}: {hs}"
            )
        if bid in free_ids:
            errors.append(
                f"step {step}: block {bid} in the free queue while held: {hs}"
            )
        if pool.blocks[bid].ref_cnt < len({r for _, r, _ in hs}):
            errors.append(
                f"step {step}: block {bid} ref_cnt {pool.blocks[bid].ref_cnt} < "
                f"{len(hs)} holders {hs}"
            )
    # A Mamba block a running request writes this step is its own.
    for gid, stm in enumerate(mgr.coordinator.single_type_managers):
        if not isinstance(stm, MambaManager):
            continue
        for req in scheduler.running:
            blocks = stm.req_to_blocks.get(req.request_id, [])
            n = req.num_computed_tokens  # advanced past this step's schedule
            first_write = max((n - 1) // BLOCK - 1, 0)
            for col in range(first_write, len(blocks)):
                b = blocks[col]
                if b.is_null:
                    continue
                others = [h for h in holders[b.block_id] if h[1] != req.request_id]
                if others and col >= (n - 1) // BLOCK:
                    errors.append(
                        f"step {step}: {req.request_id} writes block {b.block_id} "
                        f"(group {gid} col {col}) also held by {others}"
                    )
    return errors


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("num_spec", [0, 3])
@pytest.mark.parametrize("seed", range(6))
def test_salted_multiturn_keeps_block_ownership(
    async_scheduling: bool, num_spec: int, seed: int
):
    init_none_hash(sha256)
    rnd = random.Random(seed)
    scheduler = _hybrid_scheduler(
        num_blocks=260,
        num_spec=num_spec,
        max_num_seqs=6,
        async_scheduling=async_scheduling,
    )
    hasher = get_request_block_hasher(BLOCK, sha256)
    convs = [
        {
            "salt": f"s{c}",
            "tokens": [rnd.randrange(1, 900) for _ in range(rnd.randrange(40, 200))],
        }
        for c in range(8)
    ]
    live: dict[str, int] = {}
    prompts: dict[str, list[int]] = {}
    gen: dict[str, list[int]] = {}
    n_req = 0
    hits = 0
    errors: list[str] = []
    for step in range(900):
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
            sp = SamplingParams(max_tokens=rnd.randrange(4, 60), ignore_eos=True)
            sp.update_from_generation_config({}, EOS_TOKEN_ID)
            rid = f"r{n_req}-c{c}"
            n_req += 1
            req = Request(
                request_id=rid,
                prompt_token_ids=prompt,
                sampling_params=sp,
                pooling_params=None,
                block_hasher=hasher,
                cache_salt=conv["salt"],
            )
            scheduler.add_request(req)
            live[rid] = c
            prompts[rid] = prompt
        out = scheduler.schedule()
        hits += sum(1 for r in out.scheduled_new_reqs if r.num_computed_tokens > 0)
        errors += _check(scheduler, step)
        if errors:
            break
        req_ids = list(out.num_scheduled_tokens)
        sampled = []
        for rid in req_ids:
            req = scheduler.requests[rid]
            if req.num_computed_tokens < req.num_prompt_tokens:
                sampled.append([])
                continue
            drafts = out.scheduled_spec_decode_tokens.get(rid, [])
            k = rnd.randrange(0, len(drafts) + 1)
            sampled.append(list(drafts[:k]) + [rnd.randrange(1, 900)])
        mro = ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=sampled,
        )
        for rid, toks in zip(req_ids, sampled):
            gen.setdefault(rid, []).extend(toks)
        scheduler.update_from_output(out, mro)
        for rid in list(live):
            if rid not in scheduler.requests:  # finished and freed
                c = live.pop(rid)
                convs[c]["tokens"] = prompts.pop(rid) + gen.pop(rid, [])
        if num_spec:
            dec = [
                r.request_id
                for r in scheduler.running
                if r.num_computed_tokens >= r.num_prompt_tokens
            ]
            scheduler.update_draft_token_ids(
                DraftTokenIds(
                    dec, [[rnd.randrange(1, 900) for _ in range(num_spec)] for _ in dec]
                )
            )
    assert not errors, "\n".join(errors[:10])
    # The traffic must exercise the path under test: salted prefix hits.
    assert hits >= 20, hits
    print(f"seed {seed} spec {num_spec}: {n_req} requests, {hits} hits")
