"""Shared helpers for the Poka test suite."""

from __future__ import annotations

from typing import Any

from kadi.cards import Card, Color, Deck, Rank, Suit
from kadi.state import GameState, Phase, QuestionState

_UNSET: Any = object()


def c(rank: Rank | str, suit: Suit | str) -> Card:
    """Shorthand for a suit card."""

    return Card(Rank(rank), Suit(suit))


def joker(color: Color | str) -> Card:
    return Card(Rank.JOKER, joker_color=Color(color))


def make_state(
    hands: list[list[Card]],
    top: Card,
    draw: list[Card] | None = None,
    *,
    current_player: int = 0,
    direction: int = 1,
    active_suit: Suit | None | Any = _UNSET,
    active_rank: Rank | None | Any = _UNSET,
    active_color: Color | None | Any = _UNSET,
    penalty_total: int = 0,
    phase: Phase = Phase.NORMAL,
    question: QuestionState | None = None,
    turn_cards_played: int = 0,
    turn_penalty_added: bool = False,
    turn_jumps: int = 0,
    turn_reversals: int = 0,
    discard_extra: list[Card] | None = None,
    winner: int | None = None,
    is_draw: bool = False,
    move_count: int = 0,
) -> GameState:
    """Build a state directly for a focused rule test.

    The draw pile contains only ``draw``; the discard pile contains ``top``
    followed by ``discard_extra``.  Tests that care about the 54-card invariant
    should use :func:`kadi.rules.new_game` instead.
    """

    if active_suit is _UNSET:
        active_suit = top.suit
    if active_rank is _UNSET:
        active_rank = None if top.is_joker else top.rank
    if active_color is _UNSET:
        active_color = top.color

    discard = [top, *(discard_extra or [])]
    state = GameState(
        num_players=len(hands),
        hands=[list(hand) for hand in hands],
        draw_pile=Deck(list(draw or [])),
        discard_pile=discard,
        current_player=current_player,
        direction=direction,
        active_suit=active_suit,
        active_rank=active_rank,
        active_color=active_color,
        phase=phase,
        penalty_total=penalty_total,
        question=question,
        turn_cards_played=turn_cards_played,
        turn_penalty_added=turn_penalty_added,
        turn_jumps=turn_jumps,
        turn_reversals=turn_reversals,
        winner=winner,
        is_draw=is_draw,
        first_player=current_player,
        move_count=move_count,
    )
    return state
