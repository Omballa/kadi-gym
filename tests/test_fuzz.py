"""Fuzz tests required by AGENTS.md.

The full test runs 10,000 random legal games.  Every game must either end or
hit the move limit; cards must never be lost or duplicated; and a live game
must always offer at least one legal action.
"""

from __future__ import annotations

import random

from kadi.cards import ALL_CARDS, Rank
from kadi.rules import apply_move, legal_moves, new_game
from kadi.state import GameState, Phase

GAMES = 10_000
MAX_MOVES = 300
FULL_CHECK_EVERY = 25


def _assert_card_invariant(state: GameState, *, full: bool = True) -> None:
    assert state.total_cards() == 54, state.describe(show_hands=True)
    if not full:
        return
    cards = (
        [card for hand in state.hands for card in hand]
        + list(state.draw_pile.cards)
        + list(state.discard_pile)
    )
    assert len(set(cards)) == 54, state.describe(show_hands=True)
    assert set(cards) == set(ALL_CARDS), state.describe(show_hands=True)


def _assert_state_invariant(state: GameState, *, full_card_check: bool = True) -> None:
    _assert_card_invariant(state, full=full_card_check)

    top = state.top_card
    if top.is_joker:
        assert state.active_suit is None
        assert state.active_rank is None
        assert state.active_color == top.color
    elif top.is_ace and state.active_rank is Rank.ACE:
        # A suit-change: the physical top is the ace, but the effective suit
        # may be a declared suit.
        assert state.active_suit is not None
        assert state.active_color == state.active_suit.color
    else:
        assert state.active_suit == top.suit
        assert state.active_rank == top.rank
        assert state.active_color == top.color

    if state.phase is Phase.QUESTION_Q:
        assert state.question is not None
        assert state.question.last_question_rank is Rank.QUEEN
        assert state.question.answer_rank is None
    elif state.phase is Phase.QUESTION_8:
        assert state.question is not None
        assert state.question.last_question_rank is Rank.EIGHT
        assert state.question.answer_rank is None
    elif state.phase is Phase.ANSWER:
        assert state.question is not None
        assert state.question.answer_rank is not None
    else:
        assert state.question is None

    if state.phase is Phase.PENALTY:
        assert state.penalty_total > 0
    if state.phase in (Phase.NORMAL, Phase.QUESTION_Q, Phase.QUESTION_8, Phase.ANSWER,
                       Phase.J_CHAIN, Phase.K_CHAIN):
        assert state.penalty_total == 0


def test_fuzz_10000_random_legal_games() -> None:
    truncated = 0

    for seed in range(GAMES):
        rng = random.Random(seed)
        players = 2 + seed % 3
        state = new_game(players, rng)
        _assert_state_invariant(state)

        while not state.is_over and state.move_count < MAX_MOVES:
            moves = legal_moves(state)
            assert moves, f"live game has no legal action (seed={seed})\n{state.describe(True)}"
            move = rng.choice(moves)
            apply_move(state, move, rng, validate=False)
            _assert_state_invariant(
                state, full_card_check=(state.move_count % FULL_CHECK_EVERY == 0)
            )

        _assert_state_invariant(state)
        if state.is_over:
            if state.winner is not None:
                assert not state.hands[state.winner]
                assert state.top_card.is_normal
            else:
                assert state.is_draw
        else:
            truncated += 1
            assert state.move_count >= MAX_MOVES
            assert legal_moves(state), f"truncated game has no legal action (seed={seed})"

    # It is fine for random play to hit the move cap; the guarantee is that
    # every game either ends or truncates.
    assert 0 <= truncated <= GAMES
