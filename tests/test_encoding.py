"""Tests for the fixed action and observation encodings."""

from __future__ import annotations

import numpy as np

from kadi.cards import CARD_TO_INDEX, Rank, Suit
from kadi.encoding import (
    ACTION_SPACE_SIZE,
    OBSERVATION_SIZE,
    action_mask,
    encode_observation,
    index_to_move,
    legal_action_indices,
    move_to_index,
)
from kadi.rules import EndTurn, Pick, PlayAce, PlayCard, legal_moves
from kadi.state import Phase
from tests.helpers import c, make_state


def test_action_space_roundtrips() -> None:
    assert ACTION_SPACE_SIZE == 72
    for index in range(ACTION_SPACE_SIZE):
        move = index_to_move(index)
        assert move_to_index(move) == index


def test_action_mask_matches_legal_moves() -> None:
    state = make_state(
        [
            [c(Rank.SEVEN, Suit.SPADES), c(Rank.KING, Suit.HEARTS), c(Rank.ACE, Suit.FLOWERS)],
            [c(Rank.FOUR, Suit.FLOWERS)],
        ],
        c(Rank.SEVEN, Suit.HEARTS),
    )
    mask = action_mask(state)
    assert mask.shape == (ACTION_SPACE_SIZE,)
    assert mask.dtype == np.bool_
    expected = {move_to_index(move) for move in legal_moves(state)}
    assert set(np.flatnonzero(mask).tolist()) == expected
    assert legal_action_indices(state) == sorted(expected)


def test_ace_actions_are_encoded_separately() -> None:
    state = make_state(
        [[c(Rank.ACE, Suit.FLOWERS)], [c(Rank.FOUR, Suit.FLOWERS)]],
        c(Rank.SEVEN, Suit.HEARTS),
    )
    mask = action_mask(state)
    for suit in Suit:
        assert mask[move_to_index(PlayAce(c(Rank.ACE, Suit.FLOWERS), suit))]
    assert not mask[move_to_index(PlayAce(c(Rank.ACE, Suit.FLOWERS), None))]

    penalty_state = make_state(
        [[c(Rank.ACE, Suit.FLOWERS)], [c(Rank.FOUR, Suit.FLOWERS)]],
        c(Rank.TWO, Suit.HEARTS),
        penalty_total=2,
        phase=Phase.PENALTY,
    )
    mask = action_mask(penalty_state)
    assert mask[move_to_index(PlayAce(c(Rank.ACE, Suit.FLOWERS), None))]
    for suit in Suit:
        assert not mask[move_to_index(PlayAce(c(Rank.ACE, Suit.FLOWERS), suit))]


def test_observation_shape_and_range() -> None:
    state = make_state(
        [[c(Rank.SEVEN, Suit.SPADES), c(Rank.FOUR, Suit.FLOWERS)], [c(Rank.FIVE, Suit.FLOWERS)]],
        c(Rank.SEVEN, Suit.HEARTS),
        draw=[c(Rank.SIX, Suit.FLOWERS)],
    )
    obs = encode_observation(state)
    assert obs.shape == (OBSERVATION_SIZE,)
    assert obs.dtype == np.float32
    assert float(obs.min()) >= 0.0
    assert float(obs.max()) <= 1.0


def test_observation_reveals_own_hand_but_not_opponent_cards() -> None:
    mine = c(Rank.SEVEN, Suit.SPADES)
    state = make_state(
        [[mine], [c(Rank.FIVE, Suit.FLOWERS), c(Rank.SIX, Suit.FLOWERS)]],
        c(Rank.SEVEN, Suit.HEARTS),
    )
    obs = encode_observation(state)
    assert obs[CARD_TO_INDEX[mine]] == 1.0
    assert obs[CARD_TO_INDEX[c(Rank.FIVE, Suit.FLOWERS)]] == 0.0
    assert obs[CARD_TO_INDEX[c(Rank.SIX, Suit.FLOWERS)]] == 0.0


def test_observation_is_unchanged_by_hidden_opponent_cards_or_draw_order() -> None:
    top = c(Rank.SEVEN, Suit.HEARTS)
    a = make_state(
        [
            [c(Rank.EIGHT, Suit.SPADES)],
            [c(Rank.FIVE, Suit.FLOWERS), c(Rank.SIX, Suit.FLOWERS)],
        ],
        top,
        draw=[c(Rank.NINE, Suit.FLOWERS), c(Rank.TEN, Suit.FLOWERS)],
    )
    b = make_state(
        [
            [c(Rank.EIGHT, Suit.SPADES)],
            [c(Rank.FIVE, Suit.DIAMONDS), c(Rank.SIX, Suit.DIAMONDS)],
        ],
        top,
        draw=[c(Rank.TEN, Suit.FLOWERS), c(Rank.NINE, Suit.FLOWERS)],
    )
    assert np.array_equal(encode_observation(a), encode_observation(b))


def test_observation_marks_winner_and_draw() -> None:
    top = c(Rank.SEVEN, Suit.HEARTS)
    agent_win = make_state(
        [[], [c(Rank.FIVE, Suit.FLOWERS)]],
        top,
        winner=0,
        phase=Phase.GAME_OVER,
    )
    opponent_win = make_state(
        [[], [c(Rank.FIVE, Suit.FLOWERS)]],
        top,
        winner=1,
        phase=Phase.GAME_OVER,
    )
    draw = make_state(
        [[c(Rank.SIX, Suit.FLOWERS)], [c(Rank.FIVE, Suit.FLOWERS)]],
        top,
        is_draw=True,
        phase=Phase.GAME_OVER,
    )
    assert encode_observation(agent_win)[-3] == 1.0
    assert encode_observation(opponent_win)[-2] == 1.0
    assert encode_observation(draw)[-1] == 1.0


def test_action_mask_empty_after_game_over() -> None:
    state = make_state(
        [[], [c(Rank.FIVE, Suit.FLOWERS)]],
        c(Rank.SEVEN, Suit.HEARTS),
        winner=0,
        phase=Phase.GAME_OVER,
    )
    assert action_mask(state).sum() == 0
    assert legal_action_indices(state) == []
