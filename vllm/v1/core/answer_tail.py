# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The answer tail: the end of a finished turn, kept reachable so the next turn
of the same conversation resumes there instead of re-prefilling it. Owned by
``--enable-mamba-finish-checkpoint``: the tail key, the registry that keeps the
finished request's tail blocks, the hit probe, the per-group assembly, the
expiry and the config validation.

Registry entries are lookup-only. A tail key is never a block's primary hash,
so the entries are neither offloaded nor published as KV events."""

from collections import Counter
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.utils.math_utils import round_down
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    generate_block_hash_extra_keys,
    hash_block_tokens,
    make_block_hash_with_group_id,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    MambaManager,
    SingleTypeKVCacheManager,
    SlidingWindowManager,
)
from vllm.v1.request import Request, RequestStatus

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.block_pool import BlockPool

logger = init_logger(__name__)

# Marks a finished request's tail key so that it never equals a full-unit key.
FINISH_TAIL_EXTRA_KEY = "finish_tail"

# Per-request stop token table of the Mamba finish checkpoint in the worker.
MAX_FINISH_STOP_TOKEN_IDS = 128


def finish_stop_token_ids(params: "SamplingParams") -> list[int] | None:
    """The token ids check_stop ends a request on (eos_token_id is None under
    ignore_eos), or None if they do not fit the worker's table, in which case
    the request's final state is neither kept nor registered."""
    stop_token_ids = [] if params.eos_token_id is None else [params.eos_token_id]
    stop_token_ids.extend(params.stop_token_ids or ())
    if len(stop_token_ids) > MAX_FINISH_STOP_TOKEN_IDS:
        return None
    return stop_token_ids


class AnswerTailRegistry:
    """The lookup-only index of finished requests' tail blocks.

    A block is reachable from more than one key: its own prefix-cache hash plus
    the tail keys registered here. ``lengths_by_parent`` indexes the registered
    tails by the hash their key is chained on, so a hit probe only walks the
    tails that exist."""

    def __init__(self) -> None:
        self.hashes_by_block: dict[
            int, dict[BlockHashWithGroupId, tuple[BlockHash | None, int] | None]
        ] = {}
        # Registered tail lengths by the hash their key is chained on.
        self.lengths_by_parent: dict[BlockHash | None, Counter[int]] = {}

    def register(
        self,
        pool: "BlockPool",
        block_hash_with_group_id: BlockHashWithGroupId,
        block: KVCacheBlock,
        tail: tuple[BlockHash | None, int] | None = None,
    ) -> None:
        """Make ``block`` reachable from a finished request's tail key.

        ``tail`` is the parent hash and length of a tail key, indexed so that
        lookups probe only the registered tails.
        """
        assert not block.is_null
        if block.block_hash == block_hash_with_group_id or (
            pool.cached_block_hash_to_block.contain(
                block_hash_with_group_id, block.block_id
            )
        ):
            return
        tails = self.hashes_by_block.setdefault(block.block_id, {})
        tails[block_hash_with_group_id] = tail
        if tail is not None:
            parent, length = tail
            lengths = self.lengths_by_parent.setdefault(parent, Counter())
            lengths[length] += 1
        pool.cached_block_hash_to_block.insert(block_hash_with_group_id, block)

    def forget(self, block: KVCacheBlock) -> list[BlockHashWithGroupId]:
        """Drop a block's tail keys as it loses its hashes, and return them for
        the caller to remove from the prefix cache."""
        tails = self.hashes_by_block.pop(block.block_id, None)
        if tails is None:
            return []
        for tail in tails.values():
            if tail is not None:
                parent, length = tail
                lengths = self.lengths_by_parent[parent]
                lengths[length] -= 1
                if not lengths[length]:
                    del lengths[length]
                    if not lengths:
                        del self.lengths_by_parent[parent]
        return list(tails)

    def has(self, block: KVCacheBlock) -> bool:
        """Whether a block holds a tail key, whatever else it is cached under."""
        return block.block_id in self.hashes_by_block

    def clear(self) -> None:
        """Drop the registry together with the prefix cache it belongs to."""
        self.hashes_by_block.clear()
        self.lengths_by_parent.clear()


class AnswerTail:
    """The finished turns' tails of one KV cache manager: their keys, the
    registry entries that keep their blocks reachable, the hit probe and the
    per-group assembly."""

    def __init__(
        self,
        coordinator: HybridKVCacheCoordinator,
        block_pool: "BlockPool",
        caching_hash_fn: Callable[[Any], bytes],
        num_kv_cache_groups: int,
        tier_candidates: bool = False,
    ) -> None:
        self.coordinator = coordinator
        self.block_pool = block_pool
        self.caching_hash_fn = caching_hash_fn
        self.num_kv_cache_groups = num_kv_cache_groups
        # Name the tails a request could resume from for the offloading tier
        # when the GPU holds none of them (``enable_answer_tail_offload``).
        self.tier_candidates = tier_candidates
        self.validate_groups(coordinator)

    @staticmethod
    def validate_groups(coordinator: HybridKVCacheCoordinator) -> None:
        """Reject the group sets whose tail cannot be assembled on a hit.

        A hit ends inside a block whatever the prefix match unit: its shared
        tail block is privatised by the partial-hit copy-on-write, which keys on
        the block offset, so partial hash hits are not needed. A circular buffer
        (the QSA ring) is copied from the finished request's ring on a hit
        (CircularBufferManager). A sliding window may be a subclass (the
        DFlash drafter's window), whose hits need no more than the plain window.
        """
        if not (
            isinstance(coordinator, HybridKVCacheCoordinator)
            and coordinator.full_attention_group_id is not None
            and all(
                (
                    type(manager) in (FullAttentionManager, MambaManager)
                    or isinstance(manager, SlidingWindowManager)
                )
                if _prefix_cacheable(manager)
                else type(manager) is CircularBufferManager
                for manager in coordinator.single_type_managers
            )
        ):
            raise ValueError(
                "--enable-mamba-finish-checkpoint supports only models whose "
                "KV cache groups are full attention, sliding window, Mamba "
                "and circular buffers."
            )

    @staticmethod
    def should_cache_finished(
        request: Request,
        new_token_ids: list[int],
        status_before_stop: RequestStatus,
        output_is_stale: bool,
    ) -> bool:
        """Whether this stop is one the worker also detects, and so registers
        the request's final state."""
        return bool(
            new_token_ids
            and status_before_stop == RequestStatus.RUNNING
            and not output_is_stale
            and not request.resumable
            and request.status
            in (
                RequestStatus.FINISHED_STOPPED,
                RequestStatus.FINISHED_LENGTH_CAPPED,
            )
        )

    def apply_hit(
        self,
        request: Request,
        computed_blocks: tuple[list[KVCacheBlock], ...],
        num_computed_tokens: int,
        num_uncached: int,
        max_cache_hit_length: int,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        """Take a finished request's tail that ``request`` repeats, if the
        prefix-cache lookup stops short of it, and return the blocks to use,
        the tokens they cover and the updated uncached shared prefix."""
        tail_hit = self._find_finish_tail_hit(
            request, max_cache_hit_length, num_computed_tokens
        )
        if tail_hit is None:
            return computed_blocks, num_computed_tokens, num_uncached
        num_longest_hit = num_computed_tokens + num_uncached
        computed_blocks, num_new_computed_tokens = tail_hit
        num_uncached = max(0, num_longest_hit - num_new_computed_tokens)
        return computed_blocks, num_new_computed_tokens, num_uncached

    def cache_finished(self, request: Request) -> None:
        """Register the final state of a request that finished on its EOS, a
        stop token or its length limit.

        The worker keeps the state before the last token in block
        ``(num_tokens - 2) // block_size`` of every Mamba group. That block and
        the attention block holding the same position get a tail key covering
        the tokens after the last full prefix match unit, the last token
        included, and full attention also registers that unit as a lookup-only
        entry. A sliding-window group also registers the in-window blocks
        before the tail under their own keys, and a circular buffer (the ring of
        the open compression group) is kept under the tail key whole. Must run
        before the request's blocks are freed.
        """
        params = request.sampling_params
        if params is None or finish_stop_token_ids(params) is None:
            # The worker does not keep the final state of this request.
            return
        num_tokens = request.num_tokens
        pool = self.block_pool
        registry = pool.answer_tail
        hash_block_size = pool.hash_block_size
        start = round_down(num_tokens - 1, hash_block_size)
        tail_blocks: list[tuple[SingleTypeKVCacheManager, list[KVCacheBlock]]] = []
        for manager in self.coordinator.single_type_managers:
            blocks = manager.req_to_blocks.get(request.request_id, [])
            if isinstance(manager, CircularBufferManager):
                if len(blocks) != 1:
                    return
                tail_blocks.append((manager, blocks))
                continue
            if not _prefix_cacheable(manager):
                continue
            block_idx = (num_tokens - 2) // manager.block_size
            first = self._finish_window_start(manager, num_tokens - 1)
            if block_idx >= len(blocks) or any(
                block.is_null for block in blocks[first : block_idx + 1]
            ):
                return
            tail_blocks.append((manager, blocks))

        tail_hash = self._finish_tail_hash(request, start, num_tokens)
        tail = (self._finish_tail_parent(request, start), num_tokens - start)
        for manager, blocks in tail_blocks:
            if isinstance(manager, CircularBufferManager):
                registry.register(
                    pool,
                    make_block_hash_with_group_id(tail_hash, manager.kv_cache_group_id),
                    blocks[0],
                    tail,
                )
                continue
            if isinstance(manager, SlidingWindowManager):
                block_idx = (num_tokens - 2) // manager.block_size
                for j in range(self._finish_window_start(manager, num_tokens - 1), block_idx):
                    registry.register(
                        pool,
                        make_block_hash_with_group_id(
                            request.block_hashes[
                                (j + 1) * manager.block_size // hash_block_size - 1
                            ],
                            manager.kv_cache_group_id,
                        ),
                        blocks[j],
                    )
            if isinstance(manager, FullAttentionManager) and start:
                registry.register(
                    pool,
                    make_block_hash_with_group_id(
                        request.block_hashes[start // hash_block_size - 1],
                        manager.kv_cache_group_id,
                    ),
                    blocks[(start - 1) // manager.block_size],
                )
            registry.register(
                pool,
                make_block_hash_with_group_id(tail_hash, manager.kv_cache_group_id),
                blocks[(num_tokens - 2) // manager.block_size],
                tail,
            )
        # The connector's band stores the tail under these keys as the deepest
        # restore point of the conversation's run.
        request.answer_tail = (tail_hash, num_tokens - 1)
        logger.debug(
            "Registered the final state of request %s at %d tokens.",
            request.request_id,
            num_tokens - 1,
        )

    def _finish_tail_parent(self, request: Request, start: int) -> BlockHash | None:
        """The hash a tail starting at ``start`` is chained on."""
        if not start:
            return None
        return request.block_hashes[start // self.block_pool.hash_block_size - 1]

    def _finish_tail_hash(self, request: Request, start: int, end: int) -> BlockHash:
        """Hash a finished request's tail ``all_token_ids[start:end]``."""
        extra_keys, _ = generate_block_hash_extra_keys(request, start, end, 0)
        return hash_block_tokens(
            self.caching_hash_fn,
            self._finish_tail_parent(request, start),
            request.all_token_ids[start:end],
            (*(extra_keys or ()), FINISH_TAIL_EXTRA_KEY),
        )

    def _find_finish_tail_hit(
        self, request: Request, max_cache_hit_length: int, num_computed_tokens: int
    ) -> tuple[tuple[list[KVCacheBlock], ...], int] | None:
        """Find a finished request's tail that ``request`` repeats.

        Probes the tails registered by ``cache_finished`` from the deepest
        prefix match unit full attention holds down to the normal hit, longest
        first, so a hit is always longer than the normal one. A hit needs every
        group and ends one token before the finished request's last token, which
        the key covers, so it skips the EAGLE drop.
        """
        request.tail_candidates = None
        hit = self._find_gpu_tail_hit(request, max_cache_hit_length, num_computed_tokens)
        if hit is None and self.tier_candidates:
            request.tail_candidates = self._tier_candidates(request, num_computed_tokens)
        return hit

    def _tier_candidates(
        self, request: Request, num_computed_tokens: int
    ) -> list[tuple[int, BlockHash]] | None:
        """``(resume, tail_hash)`` of every tail this prompt could resume from,
        deepest first. A finished turn ends on a stop token, which the next
        prompt repeats, so each stop token past the local hit names one: the
        tail through it (a stop) and the tail just before it (a length cap).
        Uncapped: the connector probes them all in one call, and recomputed on
        every probe, so nothing here can run out."""
        params = request.sampling_params
        stops = None if params is None else finish_stop_token_ids(params)
        tokens = request.prompt_token_ids
        if not stops or tokens is None:
            return None
        stop_set = set(stops)
        hash_block_size = self.block_pool.hash_block_size
        found: list[tuple[int, BlockHash]] = []
        for idx in range(len(tokens) - 1, num_computed_tokens, -1):
            if tokens[idx] not in stop_set:
                continue
            for end in (idx + 1, idx):
                if end - 1 > num_computed_tokens:
                    start = round_down(end - 1, hash_block_size)
                    found.append(
                        (end - 1, self._finish_tail_hash(request, start, end))
                    )
        return found or None

    def _find_gpu_tail_hit(
        self, request: Request, max_cache_hit_length: int, num_computed_tokens: int
    ) -> tuple[tuple[list[KVCacheBlock], ...], int] | None:
        """The deepest tail registered on the GPU that ``request`` repeats."""
        coordinator = self.coordinator
        assert isinstance(coordinator, HybridKVCacheCoordinator)
        lengths_by_parent = self.block_pool.answer_tail.lengths_by_parent
        if not lengths_by_parent:
            return None
        hash_block_size = self.block_pool.hash_block_size
        anchor_blocks: list[list[KVCacheBlock]] = [
            [] for _ in range(self.num_kv_cache_groups)
        ]
        start = max_cache_hit_length
        for group in coordinator.attention_groups:
            if not issubclass(group.manager_cls, FullAttentionManager):
                continue
            blocks, num_hit_tokens = group.manager_cls.find_longest_cache_hit(
                block_hashes=request.block_hashes,
                max_length=max_cache_hit_length,
                kv_cache_group_ids=group.group_ids,
                block_pool=self.block_pool,
                block_size=group.block_size,
                manager_config=group.manager_config,
                alignment_tokens=hash_block_size,
            )
            start = min(start, num_hit_tokens)
            for group_id, group_blocks in zip(group.group_ids, blocks):
                anchor_blocks[group_id] = group_blocks

        # The tail covers the hit plus the finished request's last token.
        tails = sorted(
            (tail_start + length, tail_start)
            for tail_start in range(
                start,
                round_down(num_computed_tokens, hash_block_size) - 1,
                -hash_block_size,
            )
            for length in lengths_by_parent.get(
                self._finish_tail_parent(request, tail_start), ()
            )
            if num_computed_tokens + 1 < tail_start + length <= request.num_tokens
        )
        for end, tail_start in reversed(tails):
            hit_blocks = self._finish_tail_blocks(
                request, self._finish_tail_hash(request, tail_start, end), end,
                anchor_blocks,
            )
            if hit_blocks is not None:
                logger.debug(
                    "Request %s hit a finished request's tail at %d tokens.",
                    request.request_id,
                    end - 1,
                )
                return hit_blocks, end - 1
        return None

    def _finish_tail_blocks(
        self,
        request: Request,
        tail_hash: BlockHash,
        end: int,
        anchor_blocks: list[list[KVCacheBlock]],
    ) -> tuple[list[KVCacheBlock], ...] | None:
        """Every group's blocks for a resume at ``end - 1`` from the tail
        ``tail_hash``, or None if any is gone: Mamba nulls then the tail, full
        attention its anchor then the tail, a sliding window nulls, the window
        before the tail and the tail, a circular buffer its kept ring."""
        coordinator = self.coordinator
        pool = self.block_pool
        hash_block_size = pool.hash_block_size
        hit_blocks: list[list[KVCacheBlock]] = [[] for _ in range(self.num_kv_cache_groups)]
        for group in coordinator.attention_groups:
            tail_blocks = pool.get_cached_block(tail_hash, group.group_ids)
            if tail_blocks is None:
                return None
            for group_id, tail_block in zip(group.group_ids, tail_blocks):
                manager = coordinator.single_type_managers[group_id]
                num_blocks = (end - 2) // manager.block_size
                if issubclass(group.manager_cls, MambaManager):
                    prefix = [pool.null_block] * num_blocks
                elif isinstance(manager, SlidingWindowManager):
                    first = self._finish_window_start(manager, end - 1)
                    prefix = [pool.null_block] * first
                    for j in range(first, num_blocks):
                        found = pool.get_cached_block(
                            request.block_hashes[(j + 1) * manager.block_size // hash_block_size - 1],
                            [group_id],
                        )
                        if found is None:
                            return None
                        prefix.append(found[0])
                else:
                    prefix = anchor_blocks[group_id][:num_blocks]
                hit_blocks[group_id] = [*prefix, tail_block]
        for group_id, manager in enumerate(coordinator.single_type_managers):
            if isinstance(manager, CircularBufferManager):
                ring = pool.get_cached_block(tail_hash, [group_id])
                if ring is None:
                    return None
                hit_blocks[group_id] = list(ring)
        return tuple(hit_blocks)

    @staticmethod
    def _finish_window_start(manager: SingleTypeKVCacheManager, num_computed: int) -> int:
        """First block a resume at ``num_computed`` tokens reads besides the
        tail block: the window start for a sliding window, else the tail."""
        if isinstance(manager, SlidingWindowManager):
            return manager.get_num_skipped_tokens(num_computed) // manager.block_size
        return (num_computed - 1) // manager.block_size


def _prefix_cacheable(manager: SingleTypeKVCacheManager) -> bool:
    return manager.prefix_cacheable(manager.manager_config)


def validate_mamba_finish_checkpoint(vllm_config: "VllmConfig") -> None:
    """Validate `enable_mamba_finish_checkpoint` against the rest of the config."""
    if vllm_config.cache_config.enable_answer_tail_offload and not (
        vllm_config.cache_config.enable_mamba_finish_checkpoint
        and vllm_config.kv_transfer_config is not None
        and vllm_config.kv_transfer_config.kv_connector == "OffloadingConnector"
    ):
        raise ValueError(
            "--enable-answer-tail-offload needs --enable-mamba-finish-checkpoint "
            "and the OffloadingConnector."
        )
    if not vllm_config.cache_config.enable_mamba_finish_checkpoint:
        return

    blockers: list[str] = []
    # Prefix caching on a hybrid model is the align mode (no mamba_cache_mode).
    if not vllm_config.cache_config.enable_prefix_caching:
        blockers.append("it needs prefix caching")
    if vllm_config.model_config is not None and not vllm_config.model_config.is_hybrid:
        blockers.append("it needs a hybrid attention and Mamba model")
    if vllm_config.parallel_config.pipeline_parallel_size > 1:
        blockers.append("pipeline parallelism is not supported")
    if (
        vllm_config.parallel_config.decode_context_parallel_size > 1
        or vllm_config.parallel_config.prefill_context_parallel_size > 1
    ):
        blockers.append("context parallelism is not supported")
    if vllm_config.kv_transfer_config is not None and (
        vllm_config.kv_transfer_config.kv_connector
        not in (None, "OffloadingConnector", "SimpleCPUOffloadConnector")
    ):
        blockers.append("only the offloading KV connectors are supported")
    spec = vllm_config.speculative_config
    draft = spec.draft_model_config if spec is not None else None
    if draft is not None and (draft.is_hybrid or draft.is_attention_free):
        blockers.append("a draft model with Mamba layers is not supported")
    if vllm_config.cache_config.use_replayssm:
        blockers.append("ReplaySSM defers the Mamba state writes")
    if vllm_config.num_prefill_lookahead_tokens > 1:
        blockers.append(
            "multi-module MTP draft KV depends on tokens past the last one"
        )
    if (
        vllm_config.kv_events_config is not None
        and vllm_config.kv_events_config.enable_kv_cache_events
    ):
        blockers.append("its cache entries are not published as KV events")

    if blockers:
        raise ValueError(
            "--enable-mamba-finish-checkpoint is not supported in this "
            f"configuration: {'; '.join(blockers)}."
        )
