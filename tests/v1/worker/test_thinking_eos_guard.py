# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The initial-reasoning EOS guard of the Model Runner V2 thinking budget.

The kernels are Triton; on a host without an accelerator these tests run them
through the Triton interpreter (TRITON_INTERPRET=1).
"""

import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform

pytest.importorskip("triton")
if not (
    current_platform.is_cuda_alike()
    or current_platform.is_xpu()
    or os.environ.get("TRITON_INTERPRET") == "1"
):
    pytest.skip(
        "needs an accelerator or the Triton interpreter", allow_module_level=True
    )

import vllm.tokenizers
import vllm.v1.worker.gpu.buffer_utils as bu
import vllm.v1.worker.gpu.sample.thinking_budget as tb
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.sample.logits_processor import LogitsContext
from vllm.v1.worker.gpu.sample.thinking_budget import ThinkingBudgetState

DEVICE = torch.device(current_platform.device_type)
GUARD_ENV = "B70_THINKING_EOS_GUARD"

START = 90  # <think>
END = 91  # </think>, the natural end
FORCED_A = 92  # the forced end string (a transition phrase, then </think>)
FORCED_B = 93
TOOL = 95  # <tool_call>
EOS_TOK = 96  # tokenizer EOS
EOS_CFG = 97  # second EOS from the model config
EOS_IDS = (EOS_TOK, EOS_CFG)
VOCAB_SIZE = 128
SLOT = 3
MAX_LEN = 64


class FakeReasoningConfig:
    reasoning_parser = "qwen3"
    reasoning_start_token_ids = [START]
    reasoning_end_token_ids = [FORCED_A, FORCED_B]
    natural_reasoning_end_token_ids = [END]


class FakeTokenizer:
    eos_token_id = EOS_TOK

    def encode(self, text, add_special_tokens=False):
        assert text == "<tool_call>"
        return [TOOL]

    def get_vocab(self):
        return {"<tool_call>": TOOL}


FAKE_MODEL_CONFIG = SimpleNamespace(
    hf_text_config=SimpleNamespace(eos_token_id=[EOS_CFG, EOS_TOK])
)


class _HostBackedTensor:
    """UvaBackedTensor without pinned memory, for a host-only run."""

    def __init__(self, size, dtype):
        self.gpu = torch.zeros(size, dtype=dtype, device=DEVICE)
        self.np = np.zeros(size, dtype=self.gpu.numpy().dtype)

    def copy_to_uva(self, n=None):
        self.gpu.copy_(torch.from_numpy(self.np))
        return self.gpu


@pytest.fixture(autouse=True)
def _host_buffers(monkeypatch):
    if DEVICE.type != "cpu":
        return
    monkeypatch.setattr(tb, "UvaBackedTensor", _HostBackedTensor)
    # The Sampler and RequestState buffers: pageable, explicit copies.
    monkeypatch.setattr(bu, "is_uva_available", lambda: False)
    monkeypatch.setattr(bu, "is_pin_memory_available", lambda: False)
    monkeypatch.setattr(
        tb,
        "async_tensor_h2d",
        lambda data, dtype, device, **kw: torch.tensor(data, dtype=dtype),
    )


@pytest.fixture
def fake_tokenizer(monkeypatch):
    monkeypatch.setattr(
        vllm.tokenizers,
        "cached_tokenizer_from_config",
        lambda model_config: FakeTokenizer(),
    )


def _req_states(tokens: list[int], prompt_len: int) -> SimpleNamespace:
    all_token_ids = torch.full((4, MAX_LEN), -1, dtype=torch.int32, device=DEVICE)
    all_token_ids[SLOT, : len(tokens)] = torch.tensor(tokens, dtype=torch.int32)
    total_len = torch.zeros(4, dtype=torch.int32, device=DEVICE)
    total_len[SLOT] = len(tokens)
    prompt = torch.zeros(4, dtype=torch.int32, device=DEVICE)
    prompt[SLOT] = prompt_len
    return SimpleNamespace(
        max_num_reqs=4,
        device=DEVICE,
        all_token_ids=SimpleNamespace(gpu=all_token_ids),
        total_len=SimpleNamespace(gpu=total_len),
        prompt_len=SimpleNamespace(gpu=prompt),
    )


def _commit(req_states: SimpleNamespace, token: int) -> None:
    """Append one sampled token, as the runner does after a step."""
    n = int(req_states.total_len.gpu[SLOT])
    req_states.all_token_ids.gpu[SLOT, n] = token
    req_states.total_len.gpu[SLOT] = n + 1


def _state(
    monkeypatch,
    req_states: SimpleNamespace,
    guard: bool,
    budget: int | None = None,
) -> tuple[ThinkingBudgetState, bool]:
    if guard:
        monkeypatch.setenv(GUARD_ENV, "1")
    else:
        monkeypatch.delenv(GUARD_ENV, raising=False)
    state = ThinkingBudgetState(req_states, FakeReasoningConfig(), FAKE_MODEL_CONFIG)
    needs = state.add_request(SLOT, SamplingParams(thinking_token_budget=budget))
    state.apply_staged_writes()
    return state, needs


def _eos_favoured_logits(rows: int) -> torch.Tensor:
    """Logits whose argmax is EOS on every row: the model wants to stop."""
    logits = torch.zeros((rows, VOCAB_SIZE), dtype=torch.float32, device=DEVICE)
    logits[:, 10] = 1.0
    logits[:, EOS_TOK] = 5.0
    logits[:, EOS_CFG] = 4.0
    return logits


def _apply(
    state: ThinkingBudgetState,
    logits: torch.Tensor,
    input_ids: list[int],
    local_pos: list[int],
) -> torch.Tensor:
    idx_mapping = torch.tensor([SLOT], dtype=torch.int32, device=DEVICE)
    state.apply(
        logits,
        LogitsContext(
            expanded_idx_mapping=torch.full(
                (len(input_ids),), SLOT, dtype=torch.int32, device=DEVICE
            ),
            idx_mapping=idx_mapping,
            idx_mapping_np=idx_mapping.cpu().numpy(),
            expanded_local_pos=torch.tensor(
                local_pos, dtype=torch.int32, device=DEVICE
            ),
            input_ids=torch.tensor(input_ids, dtype=torch.int32, device=DEVICE),
            pos=torch.zeros(len(input_ids), dtype=torch.int32, device=DEVICE),
            seq_lens_upper_bound_np=np.full(1, len(input_ids), dtype=np.int64),
        ),
    )
    return logits.cpu()


def _eos_masked(row: torch.Tensor) -> bool:
    masked = [bool(torch.isneginf(row[e])) for e in EOS_IDS]
    assert masked[0] == masked[1], "both EOS ids move together"
    return masked[0]


# A thinking-on prompt ends with an open <think>; reasoning tokens follow.
OPEN_PROMPT = [1, 2, START]
REASONING = [10, 11, 12]


@pytest.mark.parametrize("guard", [False, True])
def test_eos_during_initial_reasoning(monkeypatch, fake_tokenizer, guard):
    """The model prefers EOS inside the initial <think>: off it stops, on it
    cannot, and nothing but the EOS ids changes."""
    req_states = _req_states(OPEN_PROMPT + REASONING, prompt_len=len(OPEN_PROMPT))
    state, needs = _state(monkeypatch, req_states, guard)
    assert needs is guard

    logits = _eos_favoured_logits(1)
    before = logits.cpu()
    out = _apply(state, logits, input_ids=[REASONING[-1]], local_pos=[0])

    if not guard:
        torch.testing.assert_close(out, before)
        assert int(out[0].argmax()) == EOS_TOK
        return
    assert _eos_masked(out[0])
    assert int(out[0].argmax()) == 10
    keep = torch.ones(VOCAB_SIZE, dtype=torch.bool)
    keep[list(EOS_IDS)] = False
    torch.testing.assert_close(out[0, keep], before[0, keep])


@pytest.mark.parametrize(
    "tokens,prompt_len,masked",
    [
        # Reasoning closed naturally, now answering.
        (OPEN_PROMPT + REASONING + [END, 20, 21], 3, False),
        # Reasoning handed over to a tool call.
        (OPEN_PROMPT + REASONING + [TOOL, 20], 3, False),
        # Thinking off: the prompt carries an empty, closed block.
        ([1, 2, START, END, 20], 5, False),
        # No reasoning block in the prompt at all.
        ([1, 2, 3], 3, False),
        # A literal <think> later in the answer does not reopen the guard.
        (OPEN_PROMPT + REASONING + [END, 20, START, 21], 3, False),
        # Earlier turns closed theirs; the last one is open in the prompt.
        ([1, START, 5, END, 6, 7, START, 8], 8, True),
        # A resumed request: prompt plus output that is still reasoning.
        ([1, START, 5, END, 6, START] + REASONING, 6, True),
    ],
)
def test_guard_scope(monkeypatch, fake_tokenizer, tokens, prompt_len, masked):
    req_states = _req_states(tokens, prompt_len)
    state, _ = _state(monkeypatch, req_states, guard=True)
    out = _apply(state, _eos_favoured_logits(1), input_ids=[tokens[-1]], local_pos=[0])
    assert _eos_masked(out[0]) is masked


def test_guard_releases_once_the_end_is_committed(monkeypatch, fake_tokenizer):
    """Step by step: masked while open, released after </think>, and a later
    literal <think> in the answer keeps it released."""
    req_states = _req_states(OPEN_PROMPT + REASONING, prompt_len=3)
    state, _ = _state(monkeypatch, req_states, guard=True)

    out = _apply(state, _eos_favoured_logits(1), [REASONING[-1]], [0])
    assert _eos_masked(out[0])

    _commit(req_states, 13)
    out = _apply(state, _eos_favoured_logits(1), [13], [0])
    assert _eos_masked(out[0])

    _commit(req_states, END)
    out = _apply(state, _eos_favoured_logits(1), [END], [0])
    assert not _eos_masked(out[0])

    for tok in (20, START, 21):
        _commit(req_states, tok)
        out = _apply(state, _eos_favoured_logits(1), [tok], [0])
        assert not _eos_masked(out[0])


@pytest.mark.parametrize("closer", [END, TOOL])
def test_guard_follows_speculative_markers(monkeypatch, fake_tokenizer, closer):
    """Verify rows: local position 0 predicts after the committed tail; a
    draft </think> or <tool_call> releases the rows after it, not before."""
    req_states = _req_states(OPEN_PROMPT + REASONING, prompt_len=3)
    state, _ = _state(monkeypatch, req_states, guard=True)
    # input_ids: the committed last token, then drafts d1 = closer, d2 = 20.
    out = _apply(
        state,
        _eos_favoured_logits(3),
        input_ids=[REASONING[-1], closer, 20],
        local_pos=[0, 1, 2],
    )
    assert [_eos_masked(out[i]) for i in range(3)] == [True, False, False]


def test_guard_keeps_the_budget_forcing(monkeypatch, fake_tokenizer):
    """With a budget that has run out the forced end marker still wins."""
    req_states = _req_states(OPEN_PROMPT + REASONING, prompt_len=3)
    state, needs = _state(monkeypatch, req_states, guard=True, budget=2)
    assert needs
    out = _apply(state, _eos_favoured_logits(1), [REASONING[-1]], [0])
    assert _eos_masked(out[0])
    assert out[0, FORCED_A] == pytest.approx(1.0e9)


def test_switch_off_budget_unchanged(monkeypatch, fake_tokenizer):
    """Switch off: the budget behaves as before (forcing, no masking)."""
    req_states = _req_states(OPEN_PROMPT + REASONING, prompt_len=3)
    state, needs = _state(monkeypatch, req_states, guard=False, budget=2)
    assert needs
    logits = _eos_favoured_logits(1)
    expected = logits.cpu()
    expected[0, FORCED_A] = 1.0e9
    torch.testing.assert_close(_apply(state, logits, [REASONING[-1]], [0]), expected)


def test_reused_slot_rescans(monkeypatch, fake_tokenizer):
    """A new request in a slot starts from its own prompt."""
    req_states = _req_states(OPEN_PROMPT + REASONING + [END, 20], prompt_len=3)
    state, _ = _state(monkeypatch, req_states, guard=True)
    out = _apply(state, _eos_favoured_logits(1), [20], [0])
    assert not _eos_masked(out[0])

    fresh = _req_states(OPEN_PROMPT + [10], prompt_len=3)
    req_states.all_token_ids.gpu.copy_(fresh.all_token_ids.gpu)
    req_states.total_len.gpu.copy_(fresh.total_len.gpu)
    state.add_request(SLOT, SamplingParams())
    state.apply_staged_writes()
    out = _apply(state, _eos_favoured_logits(1), [10], [0])
    assert _eos_masked(out[0])


def test_guard_requires_qwen3_metadata(monkeypatch, fake_tokenizer):
    req_states = _req_states(OPEN_PROMPT, prompt_len=3)
    monkeypatch.setenv(GUARD_ENV, "1")

    other = FakeReasoningConfig()
    other.reasoning_parser = "deepseek_r1"
    with pytest.raises(ValueError, match="Qwen3 reasoning metadata"):
        ThinkingBudgetState(req_states, other, FAKE_MODEL_CONFIG)

    with pytest.raises(ValueError, match="Qwen3 reasoning metadata"):
        ThinkingBudgetState(req_states, FakeReasoningConfig(), None)

    multi = FakeReasoningConfig()
    multi.reasoning_start_token_ids = [START, 1]
    with pytest.raises(ValueError, match="single-token"):
        ThinkingBudgetState(req_states, multi, FAKE_MODEL_CONFIG)

    clash = SimpleNamespace(hf_text_config=SimpleNamespace(eos_token_id=END))
    with pytest.raises(ValueError, match="Ambiguous"):
        ThinkingBudgetState(req_states, FakeReasoningConfig(), clash)


def test_switch_off_needs_no_model_metadata(monkeypatch):
    """Off, the state is built exactly as before: no tokenizer, no checks."""
    monkeypatch.delenv(GUARD_ENV, raising=False)
    req_states = _req_states(OPEN_PROMPT, prompt_len=3)
    other = FakeReasoningConfig()
    other.reasoning_parser = "deepseek_r1"
    state = ThinkingBudgetState(req_states, other, None)
    assert state.enabled and not state.require_think_close
    assert state.add_request(SLOT, SamplingParams()) is False


def test_sampler_builds_the_guard_from_model_config(monkeypatch, fake_tokenizer):
    """The serving path: Sampler hands the model config to the budget state,
    so with the switch on a greedy request with a thinking budget gets both
    the EOS mask and the forced end."""
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.states import RequestState

    monkeypatch.setenv(GUARD_ENV, "1")
    tokens = OPEN_PROMPT + REASONING
    req_states = RequestState(
        max_num_reqs=4,
        max_model_len=MAX_LEN,
        max_num_batched_tokens=16,
        num_speculative_steps=4,
        vocab_size=VOCAB_SIZE,
        device=DEVICE,
    )
    req_states.add_request(
        req_id="req",
        prompt_len=len(OPEN_PROMPT),
        all_token_ids=tokens,
        num_computed_tokens=len(tokens),
        max_tokens=32,
    )
    req_states.apply_staged_writes()
    sampler = Sampler(
        vllm_config=SimpleNamespace(
            reasoning_config=FakeReasoningConfig(),
            model_config=FAKE_MODEL_CONFIG,
        ),
        max_num_reqs=4,
        vocab_size=VOCAB_SIZE,
        device=DEVICE,
        req_states=req_states,
    )
    assert sampler.thinking_budget_state.require_think_close
    sampler.add_request(
        req_idx=SLOT,
        sampling_params=SamplingParams(temperature=0.0, thinking_token_budget=2),
    )
    sampler.apply_staged_writes()

    idx_mapping = torch.tensor([SLOT], dtype=torch.int32, device=DEVICE)
    out = sampler.apply_sampling_params(
        _eos_favoured_logits(1),
        idx_mapping.clone(),
        idx_mapping,
        idx_mapping.cpu().numpy(),
        torch.tensor([len(tokens) - 1], dtype=torch.int32, device=DEVICE),
        torch.tensor([REASONING[-1]], dtype=torch.int32, device=DEVICE),
        torch.tensor([0], dtype=torch.int32, device=DEVICE),
        np.full(1, len(tokens) - 1, dtype=np.int64),
    ).cpu()

    assert _eos_masked(out[0])
    assert out[0, FORCED_A].item() == pytest.approx(1.0e9)
