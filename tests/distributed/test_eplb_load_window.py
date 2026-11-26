# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The expert load window: every recorded step takes the next slot, so a
rearrangement plans from up to `window_size` steps, with the decode/prefill
token weighting on or off."""

from types import SimpleNamespace

import pytest
import torch

from .eplb_single_rank import (
    FakeMoEModel,
    add_model,
    physical_rows_hold,
    single_rank_eplb,
)

CONFIG = SimpleNamespace(model="fake")
WINDOW = 8
# (decode_token_weight, prefill_token_weight): the default, and weighted
WEIGHTS = [(1, 1), (2, 1)]


def _state(monkeypatch, decode, prefill):
    state = single_rank_eplb(
        monkeypatch,
        window_size=WINDOW,
        decode_token_weight=decode,
        prefill_token_weight=prefill,
    )
    model = FakeMoEModel(num_layers=1, num_logical=4, num_redundant=1)
    add_model(state, model)
    return state, model, next(iter(state.model_states.values()))


def _step(state, model_state, load, tokens, prefill_tokens=0):
    state.prepare_forward(
        CONFIG,
        tokens,
        num_prefill_tokens=prefill_tokens,  # type: ignore[arg-type]
    )
    row = model_state.expert_load_pass[0]
    row.zero_()
    row[: len(load)] = torch.tensor(load, dtype=torch.int32)
    state.step()


@pytest.mark.parametrize("decode,prefill", WEIGHTS)
@pytest.mark.parametrize("steps", [1, 5, WINDOW, WINDOW + 5])
def test_every_recorded_step_takes_the_next_window_slot(
    monkeypatch, decode, prefill, steps
):
    state, _, model_state = _state(monkeypatch, decode, prefill)
    assert state.expert_rearrangement_step_interval == 0  # observing
    loads = [[k + 1, 0, 0, 0, 0] for k in range(steps)]
    for load in loads:
        _step(state, model_state, load, tokens=load[0])
    assert state.window_fill == min(steps, WINDOW)
    assert state.expert_load_window_step == steps % WINDOW
    # The window holds the last `WINDOW` steps, each in its own slot.
    held = sorted(model_state.expert_load_window[:, 0, 0].tolist())
    want = sorted([load[0] for load in loads[-WINDOW:]])
    assert held[-len(want) :] == want
    assert held[: WINDOW - len(want)] == [0] * (WINDOW - len(want))


@pytest.mark.parametrize(
    "decode,prefill,want",
    [
        # every step counts once: 6 decode steps of 8 tokens on expert 3
        # outweigh one prefill step of 20 tokens on expert 1
        (1, 1, [0, 20, 0, 48]),
        # weighted: each decode step counts twice
        (2, 1, [0, 20, 0, 96]),
    ],
)
def test_the_plan_reads_every_step_of_the_window(monkeypatch, decode, prefill, want):
    state, model, model_state = _state(monkeypatch, decode, prefill)
    seen = []
    real = state.policy.rebalance_experts

    def spy(stats, *args):
        seen.append(stats.global_expert_load_window.clone())
        return real(stats, *args)

    monkeypatch.setattr(state.policy, "rebalance_experts", spy)
    for _ in range(6):
        _step(state, model_state, [0, 0, 0, 8, 0], tokens=8)
    _step(state, model_state, [0, 20, 0, 0, 0], tokens=20, prefill_tokens=20)
    assert state.window_fill == 7
    state.rearrange()
    assert seen[0][0].tolist() == pytest.approx(want)
    phy2log = model_state.physical_to_logical_map[0].tolist()
    assert phy2log.count(3) == 2, phy2log  # the decode expert gets the replica
    assert physical_rows_hold(model, state)
